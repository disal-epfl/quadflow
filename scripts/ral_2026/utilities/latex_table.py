"""
LaTeX tables of the RAL 2026 paper (scripts/ral_2026): Tables I-IV and the supplementary tables, saved as raw LaTeX
(.txt) and as a compiled preview (.pdf), and strict_mean() for the averages of the results.
"""
import os
import shutil
import logging
import subprocess
import tempfile
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

import numpy as np



# Metrics for which a higher value is better; for all other metrics a lower value is better
HIGHER_IS_BETTER = {"cos_sim"}

# Horizontal space between columns (\tabcolsep, LaTeX default 6pt), reduced so that the tables fit the column width
# (Tables II and III of the paper)
TABLE_COLUMN_SEP = "4pt"

# Horizontal space between columns of the measurement table (Table IV of the paper)
MEASUREMENT_TABLE_COLUMN_SEP = "4pt"

# Horizontal space between columns of the quadcopter table (Table I of the paper)
QUADCOPTER_TABLE_COLUMN_SEP = "3.5pt"

# Headers of the label columns and of the value columns of the measurement table (Table IV of the paper)
MEASUREMENT_LABEL_HEADERS = ["Model", "Estimation", "Cores"]
MEASUREMENT_COLUMNS = [("Time [s]", ("time", "median")), ("Peak Memory [MB]", ("memory", "median"))]

# Header of the quadcopter table (Table I of the paper): (name, unit) of each column
QUADCOPTER_HEADER = [
    (r"\textbf{Quadcopter}", ""),
    (r"\textbf{Manufacturer}", ""),
    (r"\textbf{Mass}", r"[\si{\gram}]"),
    (r"\textbf{Rotor diam.}", r"[\si{\milli\metre}]"),
    (r"$\mathbf{D}$", r"[\si{\milli\metre}]"),
    (r"$\mathbf{U_i}$", r"[\si{\metre\per\second}]"),
]

# Width of a column (table) and of the text (table*) of the IEEE two-column paper, used for the PDF preview
PREVIEW_COLUMN_WIDTH = "252pt"
PREVIEW_TEXT_WIDTH = "516pt"

# Number of decimals of the values if a table does not define number_of_decimals
DEFAULT_NUM_DECIMALS = 3

# Significant digits of the values of the measurement table if it does not define number_of_significant_digits
DEFAULT_NUM_SIGNIFICANT_DIGITS = 3

# Decimals kept before rounding to remove floating-point noise, e.g. 0.8884999999999999 -> 0.8885
FLOAT_NOISE_DECIMALS = 12

# LaTeX compilers tried in this order to create the PDF: (executable, arguments before the .tex file)
LATEX_COMPILERS = [
    ("tectonic", ["--chatter", "minimal"]),       # first: fetches missing packages (booktabs, siunitx) itself
    ("pdflatex", ["-interaction=nonstopmode", "-halt-on-error"]),
    ("lualatex", ["-interaction=nonstopmode", "-halt-on-error"]),
    ("xelatex", ["-interaction=nonstopmode", "-halt-on-error"]),
]

# Document wrapping a table to compile it on its own as a rough preview (the final layout is done in the paper):
# article class in 10pt with the text width of the paper: the column width for a table, the text width for a table*
# (<<WIDTH>>), so that a table too wide for the paper overflows the preview too (the preview uses Computer Modern,
# which is about 8 % wider than the Times font of the paper). As in the IEEE paper, floats are set in footnote size;
# float pages start at the top. The tables use booktabs rules (IEEE three-line style); if booktabs is not installed,
# the rules fall back to \hline with the booktabs gaps, so that vertical lines do not touch the horizontal rules. The
# macros of the paper that the captions and cells use fall back to plain text if their package is not installed:
# \SI and \si (siunitx), \cref (cleveref) and \ac (acronym). \href prints the text without link. \cite and \cref
# print "?" since the preview has no bibliography and no equations.
LATEX_DOCUMENT = r"""\documentclass[10pt]{article}
\usepackage[a4paper,textwidth=<<WIDTH>>,top=2cm]{geometry}
\usepackage{amsmath}
\IfFileExists{booktabs.sty}{\usepackage{booktabs}}{}
\ifdefined\toprule\else
    \def\toprule{\hline\noalign{\vskip 2pt}}
    \def\midrule{\noalign{\vskip 2pt}\hline\noalign{\vskip 2pt}}
    \def\bottomrule{\noalign{\vskip 2pt}\hline}
    \def\addlinespace{\noalign{\vskip 0.5em}}
\fi
\IfFileExists{siunitx.sty}{\usepackage{siunitx}}{}
\providecommand{\SI}[2]{#1~m/s}
\providecommand{\si}[1]{{\def\gram{g}\def\milli{m}\def\metre{m}\def\per{/}\def\second{s}#1}}
\providecommand{\href}[2]{#2}
\IfFileExists{cleveref.sty}{\usepackage{cleveref}}{}
\providecommand{\cref}[1]{(?)}
\providecommand{\ac}[1]{#1}
\makeatletter
\setlength{\@fptop}{0pt}
\g@addto@macro\@floatboxreset{\footnotesize}
\makeatother
\pagestyle{empty}
\begin{document}
<<TABLE>>
\end{document}
"""


def create_latex_table(
    results: Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]],
    configs: Dict[str, Any],
) -> Dict[str, str]:
    """
    Create every LaTeX table defined in configs['latex_tables'] and save it as
    <save_path>/<table_name>.txt (raw LaTeX) and <save_path>/<table_name>.pdf (compiled).
    Each table has one row per entry of `drones`, the label columns on the left, and one column per
    (column, subcolumn), e.g. per (metric, region). The best value of each column among all rows is printed in bold.
    A header (label column header or column name) may span several header rows: its lines are separated by a newline
    ("\\n" in a double-quoted YAML string), e.g. "RMSE\\n[m/s]", and aligned with the last header row. With several
    subcolumns, the lines are joined with spaces instead.
    Args:
        results (Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]]): Evaluation results,
            results[group][drone][metric][region] = [Nw] per-crossflow values.
        configs (Dict[str, Any]): Configuration dictionary. Each entry of configs['latex_tables'] contains:
            - average_crossflows (bool): Average the values over the crossflows of each drone.
            - groups (List[str]): Testing group of each row.
            - drones (List[str]): Drone of each row, or "average" for the mean of the drone rows of the same group
                (or of all drones of the group in the results if the table has no drone rows of that group).
                An entry of groups and/or drones may be a list (nested list): the row is then the mean over the
                (group, drone) pairs of the list, e.g. groups [[group_a, group_b], ...] and drones [[DroneA, DroneB], ...]
                average DroneA of group_a and DroneB of group_b. A single group or drone is used for every element of
                the other list, and a drone "average" in a list stands for the mean over all drones of its group.
            - label_columns (Dict[str, List[str]]): Label columns printed on the left, in this order, as
                {column header: label of each row}, e.g. {"Model": [...], "Reference": [...]}. The first label column
                is left-aligned, the others are centered. A label may be empty, e.g. to not repeat a model name.
            - columns (List[str]): Metrics, e.g. ["rmse", "rmse_mag", "cos_sim"].
            - subcolumns (List[str]): Regions, e.g. ["all", "near", "far", "above"].
            - column_names (List[str]): Header of each metric. The arrow of the direction of improvement is appended
                to its first line.
            - number_of_decimals (int, optional): Decimals of the values, rounded half away from zero.
                Values equal after rounding are all marked as best. Default: 3.
            - row_groups (List[int], optional): Number of rows of each group of consecutive rows, separated by
                \\addlinespace, e.g. [4, 1, 3]. The numbers must add up to the number of rows. Default: one group.
            - wide (bool, optional): Table spanning both columns of the paper (table*) instead of one (table).
                Default: true.
            - save_path (str): Directory where the .txt and .pdf files are saved.
            - caption (str, optional): Caption of the table. Default: comparison with the simulation,
                averaged over the crossflows of the testing groups.
            - label (str, optional): Label of the table. Default: "tab:<table_name>".
    Returns:
        latex_tables (Dict[str, str]): LaTeX code of each table, latex_tables[table_name].
    """
    latex_tables = {}
    for table_name, table_cfgs in configs['latex_tables'].items():

        rows = table_rows(
            results=results,
            table_cfgs=table_cfgs,
        )
        caption = table_cfgs.get('caption', default_caption(
            configs=configs,
            groups=table_cfgs['groups'],
        ))
        latex_tables[table_name] = format_table(
            rows=rows,
            table_cfgs=table_cfgs,
            caption=caption,
            label=table_cfgs.get('label', f"tab:{table_name}"),
        )
        save_table(
            latex_table=latex_tables[table_name],
            save_path=table_cfgs['save_path'],
            table_name=table_name,
        )

    return latex_tables


def save_table(
    latex_table: str,
    save_path: str,
    table_name: str,
) -> None:
    """
    Save a table as <save_path>/<table_name>.txt (raw LaTeX) and <save_path>/<table_name>.pdf (compiled preview).
    Args:
        latex_table (str): LaTeX code of the table.
        save_path (str): Directory where the .txt and .pdf files are saved.
        table_name (str): File name of the table without extension.
    """
    os.makedirs(save_path, exist_ok=True)
    txt_path = os.path.join(save_path, f"{table_name}.txt")
    with open(txt_path, 'w') as f:
        f.write(latex_table)
    logging.info(f"Saved LaTeX table to {txt_path}")

    compile_table(
        latex_table=latex_table,
        pdf_path=os.path.join(save_path, f"{table_name}.pdf"),
    )


def table_rows(
    results: Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]],
    table_cfgs: Dict[str, Any],
) -> List[Tuple[List[str], bool, Dict[Tuple[str, str], float]]]:
    """
    Values of each row of a table.
    Args:
        results (Dict[str, Dict[str, Dict[str, Dict[str, np.ndarray]]]]): results[group][drone][metric][region] = [Nw].
        table_cfgs (Dict[str, Any]): Configuration of the table (see create_latex_table()).
    Returns:
        rows (List[Tuple[List[str], bool, Dict[Tuple[str, str], float]]]): (labels, is_average, values) of each row,
            labels[k] = label of the k-th label column, values[(metric, region)] = value.
    """
    if not table_cfgs['average_crossflows']:
        raise NotImplementedError("Only tables averaged over the crossflows are implemented (average_crossflows: true).")
    num_rows = len(table_cfgs['groups'])
    if len(table_cfgs['drones']) != num_rows:
        raise ValueError(f"groups and drones must have the same length, got {num_rows} and {len(table_cfgs['drones'])}.")
    label_columns = table_cfgs['label_columns']
    if not label_columns:
        raise ValueError("label_columns must define at least one label column.")
    for header, labels in label_columns.items():
        if len(labels) != num_rows:
            raise ValueError(f"Label column '{header}' has {len(labels)} labels, but the table has {num_rows} rows.")
    row_labels = [[str(label_columns[header][i]) for header in label_columns] for i in range(num_rows)]
    columns = [(metric, region) for metric in table_cfgs['columns'] for region in table_cfgs['subcolumns']]

    def drone_values(group: str, drone: str) -> Dict[Tuple[str, str], float]:
        """Values of one drone of one group, averaged over the crossflows."""
        if group not in results or drone not in results[group]:
            raise ValueError(f"No results for drone '{drone}' in group '{group}'.")
        return {
            (metric, region): strict_mean(results[group][drone][metric][region])
            for metric, region in columns
        }

    def group_values(group: str) -> List[Dict[Tuple[str, str], float]]:
        """Values of all drones of a group in the results, each averaged over the crossflows."""
        if group not in results or not results[group]:
            raise ValueError(f"No results of group '{group}' to average.")
        return [drone_values(group, dt) for dt in results[group]]

    def is_nested(i: int) -> bool:
        return isinstance(table_cfgs['groups'][i], list) or isinstance(table_cfgs['drones'][i], list)

    # Drone rows (a single drone of a single group): average over the crossflows
    values_drones: Dict[int, Dict[Tuple[str, str], float]] = {}
    for i, (group, drone) in enumerate(zip(table_cfgs['groups'], table_cfgs['drones'])):
        if is_nested(i) or drone == 'average':
            continue
        values_drones[i] = drone_values(group, drone)

    # Average rows: average over the drone rows of the same group, or over all drones of the group
    # in the results if the table has no drone rows of that group (e.g. a baseline shown as one row)
    rows = []
    for i, (group, drone, labels) in enumerate(zip(table_cfgs['groups'], table_cfgs['drones'], row_labels)):
        if is_nested(i):
            # Nested row: mean over the (group, drone) pairs of the lists
            groups_i = group if isinstance(group, list) else None
            drones_i = drone if isinstance(drone, list) else None
            if groups_i is not None and drones_i is not None and len(groups_i) != len(drones_i):
                raise ValueError(f"Row '{', '.join(labels)}': the nested groups and drones must have the same length, "
                                 f"got {len(groups_i)} and {len(drones_i)}.")
            num_pairs = len(groups_i if groups_i is not None else drones_i)
            if num_pairs == 0:
                raise ValueError(f"Row '{', '.join(labels)}' has an empty list of groups or drones.")
            pairs = zip(groups_i if groups_i is not None else [group] * num_pairs,
                        drones_i if drones_i is not None else [drone] * num_pairs)
            averaged = []
            for g, d in pairs:
                if d == 'average':
                    averaged.append({column: strict_mean([values[column] for values in group_values(g)])
                                     for column in columns})
                else:
                    averaged.append(drone_values(g, d))
            rows.append((labels, True, {
                column: strict_mean([values[column] for values in averaged])
                for column in columns
            }))
            continue
        if drone != 'average':
            rows.append((labels, False, values_drones[i]))
            continue
        same_group = [values_drones[j] for j in values_drones if table_cfgs['groups'][j] == group]
        if not same_group:
            same_group = group_values(group)
        rows.append((labels, True, {
            column: strict_mean([values[column] for values in same_group])
            for column in columns
        }))

    return rows


def format_table(
    rows: List[Tuple[str, bool, Dict[Tuple[str, str], float]]],
    table_cfgs: Dict[str, Any],
    caption: str,
    label: str,
) -> str:
    """
    Args:
        rows (List[Tuple[List[str], bool, Dict[Tuple[str, str], float]]]): (labels, is_average, values) of each row
            (see table_rows()).
        table_cfgs (Dict[str, Any]): Configuration of the table (see create_latex_table()).
        caption (str): Caption of the table.
        label (str): Label of the table.
    Returns:
        latex_table (str): LaTeX code of the table.
    """
    metrics = table_cfgs['columns']
    regions = table_cfgs['subcolumns']
    num_regions = len(regions)
    num_decimals = table_cfgs.get('number_of_decimals', DEFAULT_NUM_DECIMALS)
    label_headers = [header.split("\n") for header in table_cfgs['label_columns']]
    metric_names = [name.split("\n") for name in table_cfgs['column_names']]
    if num_regions > 1:
        # The metric names and the region names have one header row each
        label_headers = [[" ".join(lines)] for lines in label_headers]
        metric_names = [[" ".join(lines)] for lines in metric_names]
    environment = "table*" if table_cfgs.get('wide', True) else "table"

    # Values as displayed: the averages are computed from the unrounded values, then every value is rounded
    rounded = [
        {column: round_value(value, num_decimals) for column, value in values.items()}
        for _, _, values in rows
    ]

    # Column format (IEEE three-line style): first label column left-aligned, the other labels and the values
    # centered, no vertical rules in the body
    column_format = "l" + "c" * (len(label_headers) - 1) + "c" * (num_regions * len(metrics))

    def bold(text: str) -> str:
        return rf"\textbf{{{text}}}" if text else ""

    def arrow(metric: str) -> str:
        """Direction of improvement of a metric."""
        return r"$\uparrow$" if metric in HIGHER_IS_BETTER else r"$\downarrow$"

    def bottom_aligned(lines: List[str], num_rows: int) -> List[str]:
        """Lines of a header in num_rows header rows, aligned with the last row (empty rows above)."""
        return [""] * (num_rows - len(lines)) + lines

    if num_regions == 1:
        # Header: label column headers and metric names (the first line with the direction of improvement), each over
        # as many header rows as it has lines, aligned with the last header row. No vertical rules.
        num_header_rows = max(len(lines) for lines in label_headers + metric_names)
        header_cells = [bottom_aligned([bold(line) for line in lines], num_header_rows) for lines in label_headers]
        for metric, lines in zip(metrics, metric_names):
            cells = [bold(line) for line in lines]
            cells[0] = f"{cells[0]} {arrow(metric)}"
            header_cells.append(bottom_aligned(cells, num_header_rows))
        header_rows = [[cells[r] for cells in header_cells] for r in range(num_header_rows)]
    else:
        # Header: metric names with the direction of improvement, then the label column headers and the region
        # names. The vertical rule between metrics is only drawn in these two rows, by the multicolumn of the metric
        # name and of the last region of each metric (except the last metric).
        header_metrics = []
        header_regions = []
        for k, (metric, lines) in enumerate(zip(metrics, metric_names)):
            last_metric = (k == len(metrics) - 1)
            border = "c" if last_metric else "c|"
            header_metrics.append(rf"\multicolumn{{{num_regions}}}{{{border}}}{{\textbf{{{lines[0]} {arrow(metric)}}}}}")
            for j, region in enumerate(regions):
                header_region = bold(region.capitalize())
                if j == num_regions - 1 and not last_metric:
                    header_region = rf"\multicolumn{{1}}{{c|}}{{{header_region}}}"
                header_regions.append(header_region)
        header_rows = [
            [""] * len(label_headers) + header_metrics,
            [bold(lines[0]) for lines in label_headers] + header_regions,
        ]

    # Rows after which \addlinespace separates two groups of rows
    row_groups = table_cfgs.get('row_groups', [len(rows)])
    if sum(row_groups) != len(rows) or any(size < 1 for size in row_groups):
        raise ValueError(f"row_groups {row_groups} must be positive and add up to the number of rows ({len(rows)}).")
    group_ends = set(np.cumsum(row_groups)[:-1].tolist())

    # Best rounded value of each column among all rows (drone and average rows)
    best = {}
    for metric in metrics:
        for region in regions:
            values = [rounded[i][(metric, region)] for i in range(len(rows))
                      if rounded[i][(metric, region)] is not None]
            if values:
                best[(metric, region)] = max(values) if metric in HIGHER_IS_BETTER else min(values)

    # IEEE style: caption above the table, only top, header and bottom rules
    lines = [
        rf"\begin{{{environment}}}[t]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        rf"    \setlength{{\tabcolsep}}{{{TABLE_COLUMN_SEP}}}",
        rf"    \begin{{tabular}}{{{column_format}}}",
        r"        \toprule",
    ]
    lines += ["        " + " & ".join(cells) + r" \\" for cells in header_rows]
    lines.append(r"        \midrule")
    for i, (labels, _, _) in enumerate(rows):
        if i in group_ends:
            lines.append(r"        \addlinespace")
        cells = []
        for metric in metrics:
            for region in regions:
                value = rounded[i][(metric, region)]
                cell = f"{value:f}" if value is not None else "--"
                if value is not None and value == best.get((metric, region)):
                    cell = rf"\textbf{{{cell}}}"
                cells.append(cell)
        lines.append("        " + " & ".join(labels + cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        rf"\end{{{environment}}}",
    ]
    return "\n".join(lines) + "\n"


def create_measurement_table(
    rows: List[Tuple[List[str], Dict[Tuple, float]]],
    configs: Dict[str, Any],
) -> str:
    """
    Create the table of the time and memory measurements (Table IV of the paper, see
    scripts/ral_2026/table4_runtime_memory.py) and save it as <save_path>/<name>.txt (raw LaTeX) and
    <save_path>/<name>.pdf (compiled).
    Args:
        rows (List[Tuple[List[str], Dict[Tuple, float]]]): (labels, values) of each row, labels = [model, estimation,
            number of cores] and values with the keys of MEASUREMENT_COLUMNS and ("size",), e.g. values[("time", "median")].
        configs (Dict[str, Any]): Configuration dictionary. configs['time_measurements']['table'] contains:
            - save_path (str): Directory where the .txt and .pdf files are saved.
            - caption (str): Caption of the table.
            - number_of_significant_digits (int, optional): Significant digits of all values, which are printed in
              scientific notation, e.g. $3.45{\cdot}10^{-3}$. Default: 3.
            - name (str, optional): File name of the table. Default: "table_time_memory".
            - label (str, optional): Label of the table. Default: "tab:<name>".
    Returns:
        latex_table (str): LaTeX code of the table.
    """
    table_cfgs = configs['time_measurements']['table']
    table_name = table_cfgs.get('name', 'table_time_memory')
    latex_table = format_measurement_table(
        rows=rows,
        num_significant_digits=table_cfgs.get('number_of_significant_digits', DEFAULT_NUM_SIGNIFICANT_DIGITS),
        caption=table_cfgs['caption'],
        label=table_cfgs.get('label', f"tab:{table_name}"),
    )
    save_table(
        latex_table=latex_table,
        save_path=table_cfgs['save_path'],
        table_name=table_name,
    )
    return latex_table


def format_measurement_table(
    rows: List[Tuple[List[str], Dict[Tuple, float]]],
    num_significant_digits: int,
    caption: str,
    label: str,
) -> str:
    """
    LaTeX code of the single-column measurement table (Table IV of the paper): booktabs rules, caption above, one header
    row (MEASUREMENT_LABEL_HEADERS and MEASUREMENT_COLUMNS), footnote size, and \\addlinespace between the models.
    The model size (value ("size",) in megabytes of the model's first row) is shown in parentheses below the model name,
    in the otherwise empty cell of the model column, so that it is not read as another model.
    Args:
        rows (List[Tuple[List[str], Dict[Tuple, float]]]): (labels, values) of each row (see create_measurement_table()).
            A label equal to the label of the previous row is left empty.
        num_significant_digits (int): Significant digits of all values, printed in scientific notation.
        caption (str): Caption of the table.
        label (str): Label of the table.
    Returns:
        latex_table (str): LaTeX code of the table.
    """
    column_format = "l" * len(MEASUREMENT_LABEL_HEADERS) + "c" * len(MEASUREMENT_COLUMNS)

    # Model size in the model column: shown in the second row of a model (consecutive rows with the same model), or
    # appended to the model name if the model has a single row. Models are separated by \addlinespace.
    size_lines = [[] for _ in rows]
    model_starts = set()
    start = 0
    while start < len(rows):
        model_starts.add(start)
        end = start
        while end < len(rows) and rows[end][0][0] == rows[start][0][0]:
            end += 1
        # e.g. 18.7 MB (the size is given in megabytes, the prefix is chosen for its magnitude)
        size = "{} {}B".format(*format_prefixed(rows[start][1][("size",)] * 1e6, num_significant_digits))
        size_lines[start + 1 if end - start >= 2 else start].append(f"({size})")
        start = end

    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \footnotesize",
        rf"    \setlength{{\tabcolsep}}{{{MEASUREMENT_TABLE_COLUMN_SEP}}}",
        rf"    \begin{{tabular}}{{{column_format}}}",
        r"        \toprule",
        "        " + " & ".join(rf"\textbf{{{header}}}"
                                for header in MEASUREMENT_LABEL_HEADERS + [h for h, _ in MEASUREMENT_COLUMNS]) + r" \\",
        r"        \midrule",
    ]
    previous_labels = [None] * len(MEASUREMENT_LABEL_HEADERS)
    for i, (labels, values) in enumerate(rows):
        if i in model_starts and i > 0:
            lines.append(r"        \addlinespace")
        # Leave a label empty if it repeats the label of the previous row (e.g. the model of several rows)
        shown_labels = []
        for k, row_label in enumerate(labels):
            same = all(labels[m] == previous_labels[m] for m in range(k + 1))
            shown_labels.append("" if same else row_label)
        previous_labels = list(labels)
        if size_lines[i]:
            shown_labels[0] = " ".join(filter(None, [shown_labels[0]] + size_lines[i]))

        cells = []
        for _, key in MEASUREMENT_COLUMNS:
            value = values.get(key, float('nan'))
            if value is None or not np.isfinite(value):
                cells.append("--")
            else:
                cells.append(format_scientific(value, num_significant_digits))
        lines.append("        " + " & ".join(shown_labels + cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def create_quadcopter_table(
    rows: List[Dict[str, Any]],
    table_cfgs: Dict[str, Any],
) -> str:
    """
    Create the table of the quadcopters (Table I of the paper, see scripts/ral_2026/table1_quadcopters.py) and save it
    as <save_path>/<name>.txt (raw LaTeX) and <save_path>/<name>.pdf (compiled).
    Args:
        rows (List[Dict[str, Any]]): One row per quadcopter with the keys
            name (str), url (Optional[str]: link of the name, None for no link), manufacturer (str),
            mass (float, g), rotor_diameter (float, mm), length_scale (float, D in mm), induced_vel (float, Ui in m/s).
        table_cfgs (Dict[str, Any]): Configuration of the table:
            - save_path (str): Directory where the .txt and .pdf files are saved.
            - caption (str): Caption of the table.
            - name (str, optional): File name of the table. Default: "table_quadcopters".
            - label (str, optional): Label of the table. Default: "tab:<name>".
    Returns:
        latex_table (str): LaTeX code of the table.
    """
    table_name = table_cfgs.get('name', 'table_quadcopters')
    latex_table = format_quadcopter_table(
        rows=rows,
        caption=table_cfgs['caption'],
        label=table_cfgs.get('label', f"tab:{table_name}"),
    )
    save_table(
        latex_table=latex_table,
        save_path=table_cfgs['save_path'],
        table_name=table_name,
    )
    return latex_table


def format_quadcopter_table(
    rows: List[Dict[str, Any]],
    caption: str,
    label: str,
) -> str:
    """
    LaTeX code of the single-column quadcopter table (Table I of the paper): booktabs rules, caption above, a header
    row with the names and one with the units (QUADCOPTER_HEADER), and footnote size. The values are rounded half away
    from zero: the mass to at most one decimal (trailing zeros removed, e.g. 34.5 and 293), the lengths to integers
    (e.g. 100.5 -> 101) and Ui to two decimals.
    Args:
        rows (List[Dict[str, Any]]): One row per quadcopter (see create_quadcopter_table()).
        caption (str): Caption of the table.
        label (str): Label of the table.
    Returns:
        latex_table (str): LaTeX code of the table.
    """
    lines = [
        r"\begin{table}[t]",
        r"    \centering",
        rf"    \caption{{{caption}}}",
        rf"    \label{{{label}}}",
        r"    \footnotesize",
        rf"    \setlength{{\tabcolsep}}{{{QUADCOPTER_TABLE_COLUMN_SEP}}}",
        r"    \begin{tabular}{ll" + "c" * (len(QUADCOPTER_HEADER) - 2) + "}",
        r"        \toprule",
        "        " + " & ".join(name for name, _ in QUADCOPTER_HEADER) + r" \\",
        "        " + " & ".join(unit for _, unit in QUADCOPTER_HEADER) + r" \\",
        r"        \midrule",
    ]
    for row in rows:
        name = rf"\href{{{row['url']}}}{{{row['name']}}}" if row.get('url') else row['name']
        cells = [
            name,
            row['manufacturer'],
            format_decimal(row['mass'], 1),
            format_decimal(row['rotor_diameter'], 0),
            format_decimal(row['length_scale'], 0),
            f"{round_value(row['induced_vel'], 2):f}",
        ]
        lines.append("        " + " & ".join(cells) + r" \\")
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def default_caption(
    configs: Dict[str, Any],
    groups: List[str],
) -> str:
    """
    Args:
        configs (Dict[str, Any]): Configuration dictionary.
        groups (List[str]): Testing groups of the rows of the table (an entry may be a list of groups).
    Returns:
        caption (str): Caption listing the crossflows the values are averaged over.
    """
    flat_groups = [g for group in groups for g in (group if isinstance(group, list) else [group])]  # nested rows
    crossflow_lists = {tuple(configs['data']['testing'][group]['crossflows']) for group in flat_groups}
    if len(crossflow_lists) == 1:
        crossflows = [format_crossflow(c) for c in crossflow_lists.pop()]
        if len(crossflows) == 1:
            listed = rf"\SI{{{crossflows[0]}}}{{\metre\per\second}}"
        else:
            listed = ", ".join(crossflows[:-1]) + rf", and \SI{{{crossflows[-1]}}}{{\metre\per\second}}"
        average = rf"average of $U_{{\infty}}=$ {listed}"
    else:
        average = "average over the freestream speeds of each testing group"
    return (f"Comparing model output to simulation over the entire three-dimensional space ({average}). "
            "The metrics are calculated for the entire domain, near- and far-field, and above the drones. ")


def round_value(
    value: float,
    num_decimals: int,
) -> Optional[Decimal]:
    """
    Round a value half away from zero to a number of decimals, based on its decimal representation
    (unlike round() and string formatting, which act on the binary value, e.g. round(2.675, 2) = 2.67).
    Floating-point noise is removed first, so that e.g. 0.8884999999999999 is rounded like 0.8885.
    Args:
        value (float): Value to round.
        num_decimals (int): Number of decimals.
    Returns:
        rounded (Optional[Decimal]): Rounded value with exactly num_decimals decimals (e.g. 0.200),
            without negative sign if it rounds to zero, or None if the value is not finite.
    """
    if not np.isfinite(value):
        return None
    exact = Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-FLOAT_NOISE_DECIMALS), rounding=ROUND_HALF_EVEN)
    rounded = exact.quantize(Decimal(1).scaleb(-num_decimals), rounding=ROUND_HALF_UP)
    return abs(rounded) if rounded == 0 else rounded


def format_decimal(
    value: float,
    max_decimals: int,
) -> str:
    """
    Format a finite value rounded half away from zero to at most max_decimals decimals (see round_value()), without
    trailing zeros, e.g. 34.5 -> "34.5", 293.0 -> "293" and 100.5 -> "101" (max_decimals = 0).
    Args:
        value (float): Finite value to format.
        max_decimals (int): Maximum number of decimals.
    Returns:
        formatted (str): Rounded value.
    """
    text = f"{round_value(value, max_decimals):f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_prefixed(
    value: float,
    num_significant_digits: int,
) -> Tuple[str, str]:
    """
    Format a finite value with a metric prefix (k, M, G, T) such that the number is below 1000, rounded half away
    from zero to a number of significant digits (see format_scientific()), e.g. 4672311 -> ("4.67", "M") and
    18700000 -> ("18.7", "M"). Integers below 1000 are printed exactly, e.g. 6 -> ("6", "").
    Args:
        value (float): Finite value to format.
        num_significant_digits (int): Number of significant digits (at least 1).
    Returns:
        number (str): Rounded number.
        prefix (str): Metric prefix of the number, "" if none.
    """
    exact = Decimal(f"{float(value):.{FLOAT_NOISE_DECIMALS}e}")
    if exact == exact.to_integral_value() and abs(exact) < 1000:
        return f"{int(exact)}", ""
    prefixes = ["", "k", "M", "G", "T"]
    for k, prefix in enumerate(prefixes):
        scaled = exact.scaleb(-3 * k)
        decimals = max(num_significant_digits - 1 - (scaled.adjusted() if scaled != 0 else 0), 0)
        rounded = scaled.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
        if rounded != 0 and scaled != 0 and rounded.adjusted() > scaled.adjusted():  # carry, e.g. 0.9996 -> 1.000
            rounded = scaled.quantize(Decimal(1).scaleb(-max(decimals - 1, 0)), rounding=ROUND_HALF_UP)
        # Next prefix if the number reaches 1000, also after rounding (e.g. 999.6 -> 1.00k)
        if abs(rounded) < 1000 or k == len(prefixes) - 1:
            return f"{abs(rounded) if rounded == 0 else rounded}", prefix


def format_scientific(
    value: float,
    num_significant_digits: int,
) -> str:
    """
    Format a finite value in scientific notation for LaTeX, rounded half away from zero to a number of significant
    digits based on its decimal representation (see round_value()), e.g. 0.0034549 -> $3.45{\cdot}10^{-3}$.
    Values with exponent 0 are printed without power of ten, e.g. 1.3149 -> $1.31$.
    Args:
        value (float): Finite value to format.
        num_significant_digits (int): Number of significant digits (at least 1).
    Returns:
        formatted (str): LaTeX math string of the value.
    """
    # Remove floating-point noise relative to the magnitude, e.g. 0.8884999999999999 -> 8.885000000000e-1
    exact = Decimal(f"{float(value):.{FLOAT_NOISE_DECIMALS}e}")
    exponent = exact.adjusted() if exact != 0 else 0
    quantum = Decimal(1).scaleb(-(num_significant_digits - 1))
    mantissa = exact.scaleb(-exponent).quantize(quantum, rounding=ROUND_HALF_UP)
    if abs(mantissa) >= 10:  # rounding carried into the next power of ten, e.g. 9.995 -> 10.0
        exponent += 1
        mantissa = exact.scaleb(-exponent).quantize(quantum, rounding=ROUND_HALF_UP)
    mantissa = abs(mantissa) if mantissa == 0 else mantissa
    if exponent == 0:
        return rf"${mantissa}$"
    # Dot in braces: no space around the binary operator, which keeps the table narrow
    return rf"${mantissa}{{\cdot}}10^{{{exponent}}}$"


def format_crossflow(
    crossflow: float,
) -> str:
    """
    Args:
        crossflow (float): Crossflow velocity in m/s.
    Returns:
        crossflow_str (str): All significant decimals, at least one, e.g. 0.0, 0.25, 3.0.
    """
    text = repr(float(crossflow))
    return text if '.' in text or 'e' in text else f"{text}.0"


def compile_table(
    latex_table: str,
    pdf_path: str,
) -> bool:
    """
    Compile a table into a PDF with the first available LaTeX compiler (see LATEX_COMPILERS), with the column width
    of the paper for a table and its text width for a table* (see LATEX_DOCUMENT).
    A warning is logged instead of raising if no compiler is available or the compilation fails.
    Args:
        latex_table (str): LaTeX code of the table.
        pdf_path (str): Destination of the PDF.
    Returns:
        success (bool): Whether the PDF was created.
    """
    compiler = next(((exe, args) for exe, args in LATEX_COMPILERS if shutil.which(exe)), None)
    if compiler is None:
        logging.warning(f"No LaTeX compiler found ({', '.join(exe for exe, _ in LATEX_COMPILERS)}), "
                        f"{pdf_path} is not created.")
        return False
    exe, args = compiler

    with tempfile.TemporaryDirectory() as tmp_dir:
        tex_path = os.path.join(tmp_dir, "table.tex")
        with open(tex_path, 'w') as f:
            width = PREVIEW_TEXT_WIDTH if r"\begin{table*}" in latex_table else PREVIEW_COLUMN_WIDTH
            f.write(LATEX_DOCUMENT.replace("<<WIDTH>>", width).replace("<<TABLE>>", latex_table))

        process = subprocess.run(
            [exe, *args, "table.tex"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0 or not os.path.exists(os.path.join(tmp_dir, "table.pdf")):
            log = (process.stdout + process.stderr).strip().splitlines()
            logging.warning(f"Compiling {pdf_path} with {exe} failed:\n" + "\n".join(log[-20:]))
            return False
        shutil.copyfile(os.path.join(tmp_dir, "table.pdf"), pdf_path)

    logging.info(f"Saved compiled LaTeX table to {pdf_path}")
    return True


def strict_mean(
    values: np.ndarray,
) -> float:
    """
    Mean that propagates missing values: the mean is NaN if any value is NaN (or there are no values), so that an
    average is never computed silently over only part of the values (e.g. of the wind speeds or drones).
    Args:
        values (np.ndarray): Values, may contain NaN.
    Returns:
        mean (float): Mean of all values, or NaN (without warning) if any value is NaN or there are no values.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return float('nan')
    return float(values.mean())
