import csv
import json
import math
import pathlib
import random
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple
from xml.etree.ElementTree import Element, SubElement, ElementTree

DATA_PATH = pathlib.Path(__file__).with_name("temp.csv")
FIGURE_PATH = pathlib.Path("figures/efficient_frontier.svg")
SUMMARY_PATH = pathlib.Path("figures/frontier_summary.json")


@dataclass
class FrontierResult:
    target_return: float
    volatility: float
    weights: List[float]


def read_close_prices(path: pathlib.Path) -> Tuple[List[str], dict[str, dict[str, float]]]:
    with path.open(newline="") as fp:
        reader = csv.reader(fp)
        metric_row = next(reader)
        ticker_row = next(reader)
        next(reader)  # skip "Date" row

        close_indices: List[int] = [i for i, metric in enumerate(metric_row) if metric == "Close"]
        tickers = [ticker_row[i] for i in close_indices]
        price_table: dict[str, dict[str, float]] = {ticker: {} for ticker in tickers}

        for row in reader:
            if not row:
                continue
            date = row[0]
            for idx, ticker in zip(close_indices, tickers):
                value = row[idx].strip()
                if value:
                    price_table[ticker][date] = float(value)
    return tickers, price_table


def compute_common_returns(tickers: Sequence[str], prices: dict[str, dict[str, float]]) -> Tuple[List[str], List[List[float]]]:
    date_sets = [set(prices[ticker].keys()) for ticker in tickers]
    common_dates = sorted(set.intersection(*date_sets))
    returns: List[List[float]] = []
    used_dates: List[str] = []

    for prev_date, curr_date in zip(common_dates[:-1], common_dates[1:]):
        row: List[float] = []
        valid = True
        for ticker in tickers:
            prev_price = prices[ticker].get(prev_date)
            curr_price = prices[ticker].get(curr_date)
            if prev_price is None or curr_price is None or prev_price == 0:
                valid = False
                break
            row.append((curr_price / prev_price) - 1.0)
        if valid:
            returns.append(row)
            used_dates.append(curr_date)
    return used_dates, returns


def mean_vector(data: Sequence[Sequence[float]]) -> List[float]:
    if not data:
        return []
    n = len(data)
    m = len(data[0])
    return [sum(row[j] for row in data) / n for j in range(m)]


def covariance_matrix(data: Sequence[Sequence[float]], mean: Sequence[float]) -> List[List[float]]:
    n = len(data)
    m = len(mean)
    if n < 2:
        return [[0.0 for _ in range(m)] for _ in range(m)]
    cov = [[0.0 for _ in range(m)] for _ in range(m)]
    for row in data:
        for i in range(m):
            for j in range(m):
                cov[i][j] += (row[i] - mean[i]) * (row[j] - mean[j])
    factor = 1.0 / (n - 1)
    for i in range(m):
        for j in range(m):
            cov[i][j] *= factor
    return cov


def gaussian_solve(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    n = len(vector)
    aug = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix encountered")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def quadratic_form(vec: Sequence[float], matrix: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for i, vi in enumerate(vec):
        row_sum = 0.0
        for j, vj in enumerate(vec):
            row_sum += matrix[i][j] * vj
        total += vi * row_sum
    return total


def solve_weights_for_target(mu: Sequence[float], cov: Sequence[Sequence[float]], target: float) -> List[float]:
    n = len(mu)
    matrix = []
    for i in range(n):
        row = list(cov[i]) + [-mu[i], -1.0]
        matrix.append(row)
    matrix.append(list(mu) + [0.0, 0.0])
    matrix.append([1.0] * n + [0.0, 0.0])
    rhs = [0.0] * n + [target, 1.0]
    solution = gaussian_solve(matrix, rhs)
    return solution[:n]


def efficient_frontier(mu: Sequence[float], cov: Sequence[Sequence[float]], num_points: int = 60) -> List[FrontierResult]:
    min_return, max_return = min(mu), max(mu)
    targets = [min_return + (max_return - min_return) * i / (num_points - 1) for i in range(num_points)]
    frontier: List[FrontierResult] = []
    for target in targets:
        weights = solve_weights_for_target(mu, cov, target)
        port_return = dot(weights, mu)
        port_var = quadratic_form(weights, cov)
        frontier.append(FrontierResult(port_return, math.sqrt(max(port_var, 0.0)), weights))
    return frontier


def solve_linear(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    return gaussian_solve(matrix, vector)


def scalar_multiply(vec: Sequence[float], scalar: float) -> List[float]:
    return [scalar * v for v in vec]


def normalize(weights: Sequence[float]) -> List[float]:
    total = sum(weights)
    if total == 0:
        return [0.0 for _ in weights]
    return [w / total for w in weights]


def max_sharpe_weights(mu: Sequence[float], cov: Sequence[Sequence[float]], risk_free: float = 0.0) -> List[float]:
    excess = [m - risk_free for m in mu]
    solution = solve_linear(cov, excess)
    return normalize(solution)


def dirichlet_sample(alpha: Sequence[float]) -> List[float]:
    samples = [random.gammavariate(a, 1.0) for a in alpha]
    total = sum(samples)
    return [s / total for s in samples]


def project(value: float, min_value: float, max_value: float, start: float, end: float) -> float:
    if math.isclose(max_value, min_value):
        return (start + end) / 2
    ratio = (value - min_value) / (max_value - min_value)
    return start + ratio * (end - start)


def add_axes(root: Element, width: int, height: int, margin_left: int, margin_bottom: int, margin_right: int, margin_top: int,
             x_ticks: Iterable[float], y_ticks: Iterable[float], x_limits: Tuple[float, float], y_limits: Tuple[float, float]) -> None:
    axis_group = SubElement(root, "g", attrib={"stroke": "#333", "stroke-width": "1.5", "fill": "none"})
    SubElement(axis_group, "line", attrib={
        "x1": str(margin_left),
        "y1": str(height - margin_bottom),
        "x2": str(width - margin_right),
        "y2": str(height - margin_bottom),
    })
    SubElement(axis_group, "line", attrib={
        "x1": str(margin_left),
        "y1": str(height - margin_bottom),
        "x2": str(margin_left),
        "y2": str(margin_top),
    })

    label_group = SubElement(root, "g", attrib={"fill": "#333", "font-size": "14", "font-family": "Arial"})

    for xt in x_ticks:
        x_pos = project(xt, x_limits[0], x_limits[1], margin_left, width - margin_right)
        SubElement(axis_group, "line", attrib={
            "x1": str(x_pos),
            "y1": str(height - margin_bottom),
            "x2": str(x_pos),
            "y2": str(height - margin_bottom + 6),
        })
        text = SubElement(label_group, "text", attrib={"x": str(x_pos), "y": str(height - margin_bottom + 24), "text-anchor": "middle"})
        text.text = f"{xt:.2f}"

    for yt in y_ticks:
        y_pos = project(yt, y_limits[0], y_limits[1], height - margin_bottom, margin_top)
        SubElement(axis_group, "line", attrib={
            "x1": str(margin_left - 6),
            "y1": str(y_pos),
            "x2": str(margin_left),
            "y2": str(y_pos),
        })
        text = SubElement(label_group, "text", attrib={"x": str(margin_left - 10), "y": str(y_pos + 5), "text-anchor": "end"})
        text.text = f"{yt:.2f}"

    title = SubElement(label_group, "text", attrib={"x": str(width / 2), "y": str(margin_top - 20), "text-anchor": "middle", "font-size": "18"})
    title.text = "Efficient Frontier (Annualized)"

    x_label = SubElement(label_group, "text", attrib={"x": str((width - margin_right + margin_left) / 2), "y": str(height - 10), "text-anchor": "middle"})
    x_label.text = "Volatility (σ)"

    y_label = SubElement(label_group, "text", attrib={
        "x": str(30),
        "y": str((margin_top + height - margin_bottom) / 2),
        "text-anchor": "middle",
        "transform": f"rotate(-90 30 {(margin_top + height - margin_bottom) / 2})",
    })
    y_label.text = "Expected Return (μ)"


def draw_points(root: Element, points: Iterable[Tuple[float, float]], color: str, radius: float, opacity: float,
                x_limits: Tuple[float, float], y_limits: Tuple[float, float],
                width: int, height: int, margin_left: int, margin_bottom: int, margin_right: int, margin_top: int) -> None:
    group = SubElement(root, "g", attrib={"fill": color, "fill-opacity": str(opacity)})
    for x, y in points:
        x_pos = project(x, x_limits[0], x_limits[1], margin_left, width - margin_right)
        y_pos = project(y, y_limits[0], y_limits[1], height - margin_bottom, margin_top)
        SubElement(group, "circle", attrib={"cx": str(x_pos), "cy": str(y_pos), "r": str(radius)})


def draw_line(root: Element, points: Iterable[Tuple[float, float]], color: str, stroke_width: float,
              x_limits: Tuple[float, float], y_limits: Tuple[float, float],
              width: int, height: int, margin_left: int, margin_bottom: int, margin_right: int, margin_top: int) -> None:
    coords = []
    for x, y in points:
        x_pos = project(x, x_limits[0], x_limits[1], margin_left, width - margin_right)
        y_pos = project(y, y_limits[0], y_limits[1], height - margin_bottom, margin_top)
        coords.append(f"{x_pos},{y_pos}")
    SubElement(root, "polyline", attrib={"points": " ".join(coords), "fill": "none", "stroke": color, "stroke-width": str(stroke_width)})


def annotate_point(root: Element, x: float, y: float, label: str, color: str,
                   x_limits: Tuple[float, float], y_limits: Tuple[float, float],
                   width: int, height: int, margin_left: int, margin_bottom: int, margin_right: int, margin_top: int) -> None:
    x_pos = project(x, x_limits[0], x_limits[1], margin_left, width - margin_right)
    y_pos = project(y, y_limits[0], y_limits[1], height - margin_bottom, margin_top)
    group = SubElement(root, "g")
    SubElement(group, "circle", attrib={
        "cx": str(x_pos),
        "cy": str(y_pos),
        "r": "7",
        "fill": color,
        "stroke": "#111",
        "stroke-width": "1"
    })
    text = SubElement(group, "text", attrib={
        "x": str(x_pos + 12),
        "y": str(y_pos - 12),
        "fill": color,
        "font-size": "13",
        "font-family": "Arial"
    })
    text.text = label


def create_frontier_svg(frontier: Sequence[FrontierResult], random_points: Sequence[Tuple[float, float]],
                        mu: Sequence[float], cov: Sequence[Sequence[float]]) -> None:
    width, height = 900, 640
    margin_left, margin_bottom, margin_right, margin_top = 90, 70, 40, 80

    vols_frontier = [res.volatility for res in frontier]
    rets_frontier = [res.target_return for res in frontier]
    rand_vols = [pt[0] for pt in random_points]
    rand_rets = [pt[1] for pt in random_points]

    x_min = min(rand_vols + vols_frontier)
    x_max = max(rand_vols + vols_frontier)
    y_min = min(rand_rets + rets_frontier)
    y_max = max(rand_rets + rets_frontier)

    x_ticks = [x_min + i * (x_max - x_min) / 4 for i in range(5)]
    y_ticks = [y_min + i * (y_max - y_min) / 4 for i in range(5)]

    root = Element("svg", attrib={
        "xmlns": "http://www.w3.org/2000/svg",
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
        "style": "background-color:#ffffff"
    })

    add_axes(root, width, height, margin_left, margin_bottom, margin_right, margin_top, x_ticks, y_ticks, (x_min, x_max), (y_min, y_max))

    draw_points(root, random_points, "#6baed6", 3, 0.6, (x_min, x_max), (y_min, y_max), width, height, margin_left, margin_bottom, margin_right, margin_top)
    draw_line(root, zip(vols_frontier, rets_frontier), "#d62728", 3, (x_min, x_max), (y_min, y_max), width, height, margin_left, margin_bottom, margin_right, margin_top)

    gmv = min(frontier, key=lambda r: r.volatility)
    msr_weights = max_sharpe_weights(mu, cov)
    msr_return = dot(msr_weights, mu)
    msr_vol = math.sqrt(max(quadratic_form(msr_weights, cov), 0.0))

    annotate_point(root, gmv.volatility, gmv.target_return, "GMV", "#1f77b4", (x_min, x_max), (y_min, y_max), width, height, margin_left, margin_bottom, margin_right, margin_top)
    annotate_point(root, msr_vol, msr_return, "Max Sharpe", "#ff7f0e", (x_min, x_max), (y_min, y_max), width, height, margin_left, margin_bottom, margin_right, margin_top)

    legend = SubElement(root, "g", attrib={"font-family": "Arial", "font-size": "13"})
    legend_x, legend_y = width - margin_right - 180, margin_top + 20
    SubElement(legend, "rect", attrib={"x": str(legend_x - 10), "y": str(legend_y - 20), "width": "170", "height": "80", "fill": "#fff", "stroke": "#ccc"})
    SubElement(legend, "circle", attrib={"cx": str(legend_x), "cy": str(legend_y), "r": "5", "fill": "#6baed6", "fill-opacity": "0.6"})
    text1 = SubElement(legend, "text", attrib={"x": str(legend_x + 12), "y": str(legend_y + 4)})
    text1.text = "Random portfolios"
    SubElement(legend, "line", attrib={"x1": str(legend_x - 5), "y1": str(legend_y + 22), "x2": str(legend_x + 5), "y2": str(legend_y + 22), "stroke": "#d62728", "stroke-width": "3"})
    text2 = SubElement(legend, "text", attrib={"x": str(legend_x + 12), "y": str(legend_y + 26)})
    text2.text = "Efficient frontier"
    SubElement(legend, "circle", attrib={"cx": str(legend_x), "cy": str(legend_y + 44), "r": "7", "fill": "#1f77b4", "stroke": "#111", "stroke-width": "1"})
    text3 = SubElement(legend, "text", attrib={"x": str(legend_x + 12), "y": str(legend_y + 48)})
    text3.text = "GMV portfolio"
    SubElement(legend, "circle", attrib={"cx": str(legend_x), "cy": str(legend_y + 64), "r": "7", "fill": "#ff7f0e", "stroke": "#111", "stroke-width": "1"})
    text4 = SubElement(legend, "text", attrib={"x": str(legend_x + 12), "y": str(legend_y + 68)})
    text4.text = "Max Sharpe"

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ElementTree(root).write(FIGURE_PATH, encoding="utf-8", xml_declaration=True)


def annualize(mean: Sequence[float], cov: Sequence[Sequence[float]], periods: int = 252) -> Tuple[List[float], List[List[float]]]:
    annual_mean = [m * periods for m in mean]
    annual_cov = [[cov[i][j] * periods for j in range(len(mean))] for i in range(len(mean))]
    return annual_mean, annual_cov


def main() -> None:
    tickers, price_table = read_close_prices(DATA_PATH)
    _, returns = compute_common_returns(tickers, price_table)
    mean_daily = mean_vector(returns)
    cov_daily = covariance_matrix(returns, mean_daily)
    mean_annual, cov_annual = annualize(mean_daily, cov_daily)

    frontier = efficient_frontier(mean_annual, cov_annual)

    random_points = []
    for _ in range(3000):
        weights = dirichlet_sample([1.0] * len(tickers))
        ret = dot(weights, mean_annual)
        vol = math.sqrt(max(quadratic_form(weights, cov_annual), 0.0))
        random_points.append((vol, ret))

    create_frontier_svg(frontier, random_points, mean_annual, cov_annual)

    gmv = min(frontier, key=lambda r: r.volatility)
    msr_weights = max_sharpe_weights(mean_annual, cov_annual)
    summary = {
        "tickers": tickers,
        "annual_returns": dict(zip(tickers, mean_annual)),
        "annual_volatility": dict(zip(tickers, [math.sqrt(cov_annual[i][i]) for i in range(len(tickers))])),
        "gmv": {
            "expected_return": gmv.target_return,
            "volatility": gmv.volatility,
            "weights": dict(zip(tickers, gmv.weights)),
        },
        "max_sharpe": {
            "expected_return": dot(msr_weights, mean_annual),
            "volatility": math.sqrt(max(quadratic_form(msr_weights, cov_annual), 0.0)),
            "weights": dict(zip(tickers, msr_weights)),
        },
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
