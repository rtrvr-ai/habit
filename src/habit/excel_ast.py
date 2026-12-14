"""Deterministic Excel Formula AST Evaluator & Disguised-Constant Anti-Cheat Detector.

Recalculates spreadsheet cell dependency DAGs from scratch (ignoring stale cached values)
and rejects algebraic tautologies such as `=14250 + 0*SUM(B2:B5)` or `=IF(SUM(B2:B5)>-1E99, c, c)`.
"""

from __future__ import annotations

import math
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from openpyxl import Workbook, load_workbook
from openpyxl.utils.cell import column_index_from_string, get_column_letter


class FormulaError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code} {detail}".rstrip())


class CircularReferenceError(ValueError):
    pass


_COORD_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?([1-9]\d*)$")
_SHEET = r"(?:'(?:[^']|'')+'|[^\W\d][\w.]*)!"
_COORD = r"\$?[A-Za-z]{1,3}\$?[1-9]\d*"
_TOKEN = re.compile(
    rf'\s*(?:(?P<string>"(?:[^"]|"")*")|'
    r'(?P<error>\#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!))|'
    rf'(?P<ref>(?:{_SHEET})?{_COORD}(?![\w.(]))|'
    r'(?P<number>(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)|'
    r'(?P<name>[^\W\d][\w.]*)|(?P<op><>|<=|>=|[=<>+*/^&:(),-]))',
    re.IGNORECASE,
)
_PRECEDENCE = {
    "=": 1,
    "<>": 1,
    ">": 1,
    "<": 1,
    "<=": 1,
    ">=": 1,
    "&": 2,
    "+": 3,
    "-": 3,
    "*": 4,
    "/": 4,
    "^": 5,
    ":": 7,
}
_COMPARE = {
    "=": operator.eq,
    "<>": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    "<=": operator.le,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class ASTNode:
    kind: str
    value: Any
    children: tuple["ASTNode", ...] = ()


class FormulaParser:
    def __init__(self, formula: str):
        source = formula[1:].strip() if formula.startswith("=") else formula.strip()
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(source):
            match = _TOKEN.match(source, pos)
            if not match or not match.lastgroup:
                raise FormulaError("#VALUE!", f"invalid formula token at '{source[pos:]}'")
            self.tokens.append((match.lastgroup, match[match.lastgroup]))
            pos = match.end()
        self.tokens.append(("end", ""))
        self.i = 0

    def take(self, token: str) -> bool:
        if self.tokens[self.i][1] == token:
            self.i += 1
            return True
        return False

    def parse(self) -> ASTNode:
        result = self.expr()
        if self.tokens[self.i][0] != "end":
            raise FormulaError("#VALUE!", "unexpected trailing operand")
        return result

    def expr(self, minimum: int = 0) -> ASTNode:
        kind, value = self.tokens[self.i]
        if kind == "end":
            raise FormulaError("#VALUE!", "missing operand")
        self.i += 1
        if kind == "number":
            left = ASTNode("literal", float(value))
        elif kind == "string":
            left = ASTNode("literal", value[1:-1].replace('""', '"'))
        elif kind in ("error", "ref"):
            left = ASTNode(kind, value)
        elif kind == "name" and self.take("("):
            args: list[ASTNode] = []
            if not self.take(")"):
                while True:
                    args.append(
                        ASTNode("literal", None)
                        if self.tokens[self.i][1] in (",", ")")
                        else self.expr()
                    )
                    if self.take(")"):
                        break
                    if not self.take(","):
                        raise FormulaError("#VALUE!", "missing comma or closing parenthesis")
            left = ASTNode("call", value.upper(), tuple(args))
        elif kind == "name" and value.upper() in ("TRUE", "FALSE"):
            left = ASTNode("literal", value.upper() == "TRUE")
        elif kind == "name":
            left = ASTNode("error", "#NAME?")
        elif value == "(":
            left = self.expr()
            if not self.take(")"):
                raise FormulaError("#VALUE!", "missing closing parenthesis")
        elif value in ("-", "+"):
            left = ASTNode("unary", value, (self.expr(6),))
        else:
            raise FormulaError("#VALUE!", "missing operand")

        while (prec := _PRECEDENCE.get(self.tokens[self.i][1], -1)) >= minimum:
            op = self.tokens[self.i][1]
            self.i += 1
            left = ASTNode("binary", op, (left, self.expr(prec + 1)))
        return left


def has_genuine_variable_dependency(node: ASTNode) -> bool:
    """Return True only if the formula AST genuinely depends on cell references (anti-tautology)."""
    if node.kind == "ref":
        return True
    if node.kind == "literal" or node.kind == "error":
        return False
    if node.kind == "unary":
        return has_genuine_variable_dependency(node.children[0])
    if node.kind == "binary":
        a, b = node.children
        zero = ASTNode("literal", 0.0)
        if node.value == "*" and (a == zero or b == zero):
            return False
        if node.value == "^" and b == zero:
            return False
        if a == b and node.value in ("-", "/", "=", "<>", "<", ">", "<=", ">="):
            return False
        return has_genuine_variable_dependency(a) or has_genuine_variable_dependency(b)
    if node.kind == "call":
        fn = node.value
        if fn == "IF" and len(node.children) >= 2:
            cond, yes = node.children[0], node.children[1]
            no = node.children[2] if len(node.children) >= 3 else ASTNode("literal", False)
            if yes == no:
                return has_genuine_variable_dependency(yes)
            if cond.kind == "literal":
                return has_genuine_variable_dependency(yes if cond.value else no)
        return any(has_genuine_variable_dependency(ch) for ch in node.children)
    return False


def formula_is_dynamic(cell_value: Any) -> bool:
    """Verify a workbook target cell contains a real non-tautological Excel formula."""
    if not isinstance(cell_value, str) or not cell_value.strip().startswith("="):
        return False
    ast = FormulaParser(cell_value.strip()).parse()
    return has_genuine_variable_dependency(ast)


def _split_ref(ref: str, current_sheet: str) -> tuple[str, str]:
    if "!" in ref:
        sh, coord = ref.split("!", 1)
        sh = sh.strip("'")
        return sh, coord.replace("$", "").upper()
    return current_sheet, ref.replace("$", "").upper()


def _expand_range(start_ref: str, end_ref: str, current_sheet: str) -> list[tuple[str, str]]:
    sh1, c1 = _split_ref(start_ref, current_sheet)
    sh2, c2 = _split_ref(end_ref, sh1)
    if sh1 != sh2:
        raise FormulaError("#VALUE!", "cross-sheet range unsupported")
    m1, m2 = _COORD_RE.match(c1), _COORD_RE.match(c2)
    if not m1 or not m2:
        raise FormulaError("#REF!", f"invalid range {start_ref}:{end_ref}")
    col1, row1 = column_index_from_string(m1.group(1)), int(m1.group(2))
    col2, row2 = column_index_from_string(m2.group(1)), int(m2.group(2))
    cells: list[tuple[str, str]] = []
    for r in range(min(row1, row2), max(row1, row2) + 1):
        for c in range(min(col1, col2), max(col1, col2) + 1):
            cells.append((sh1, f"{get_column_letter(c)}{r}"))
    return cells


class WorkbookCalculator:
    """In-memory deterministic Excel workbook evaluator over `{sheet_name: {cell: raw_or_formula}}`."""

    def __init__(self, sheets: Mapping[str, Mapping[str, Any]]):
        self.sheets: dict[str, dict[str, Any]] = {
            s: {k.replace("$", "").upper(): v for k, v in cells.items()}
            for s, cells in sheets.items()
        }
        self._cache: dict[tuple[str, str], Any] = {}
        self._visiting: list[tuple[str, str]] = []

    @classmethod
    def from_xlsx(cls, path: str | Path) -> "WorkbookCalculator":
        """Load raw formulas and literals from an on-disk .xlsx file (ignoring cached values)."""
        wb = load_workbook(filename=Path(path), data_only=False)
        try:
            sheets: dict[str, dict[str, Any]] = {}
            for name in wb.sheetnames:
                ws = wb[name]
                cells: dict[str, Any] = {}
                for row in ws.iter_rows(values_only=False):
                    for cell in row:
                        if cell.value is not None:
                            cells[cell.coordinate.upper()] = cell.value
                sheets[name] = cells
            return cls(sheets)
        finally:
            wb.close()

    def to_xlsx(self, path: str | Path) -> Path:
        """Write current formulas and cell literals to an .xlsx workbook on disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        default_ws = wb.active
        for idx, (sheet_name, cells) in enumerate(self.sheets.items()):
            ws = default_ws if idx == 0 and default_ws is not None else wb.create_sheet(title=sheet_name)
            ws.title = sheet_name
            for coord, val in sorted(cells.items()):
                ws[coord] = val
        wb.save(out)
        wb.close()
        return out

    def evaluate_cell(self, sheet: str, coord: str) -> Any:
        key = (sheet, coord.replace("$", "").upper())
        if key in self._cache:
            return self._cache[key]
        if key in self._visiting:
            cycle = " -> ".join(f"{s}!{c}" for s, c in self._visiting + [key])
            raise CircularReferenceError(f"Circular formula reference: {cycle}")
        if sheet not in self.sheets:
            raise FormulaError("#REF!", f"unknown sheet {sheet}")
        raw = self.sheets[sheet].get(key[1], 0.0)
        if not isinstance(raw, str) or not raw.strip().startswith("="):
            return raw

        self._visiting.append(key)
        try:
            ast = FormulaParser(raw.strip()).parse()
            val = self._eval_node(ast, sheet)
            self._cache[key] = val
            return val
        finally:
            self._visiting.pop()

    def evaluate_all(self) -> dict[str, dict[str, Any]]:
        return {
            sheet: {coord: self.evaluate_cell(sheet, coord) for coord in cells}
            for sheet, cells in self.sheets.items()
        }

    def _to_num(self, val: Any) -> float:
        if val is None or val == "":
            return 0.0
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        if isinstance(val, (int, float)):
            return float(val)
        try:
            return float(val)
        except (TypeError, ValueError) as exc:
            raise FormulaError("#VALUE!", f"non-numeric value {val!r}") from exc

    def _eval_arg_values(self, node: ASTNode, sheet: str) -> list[Any]:
        if node.kind == "binary" and node.value == ":":
            a, b = node.children
            if a.kind != "ref" or b.kind != "ref":
                raise FormulaError("#VALUE!", "range bounds must be cell references")
            return [self.evaluate_cell(s, c) for s, c in _expand_range(a.value, b.value, sheet)]
        return [self._eval_node(node, sheet)]

    def _eval_node(self, node: ASTNode, sheet: str) -> Any:
        if node.kind == "literal":
            return node.value
        if node.kind == "error":
            raise FormulaError(node.value)
        if node.kind == "ref":
            sh, c = _split_ref(node.value, sheet)
            return self.evaluate_cell(sh, c)
        if node.kind == "unary":
            v = self._to_num(self._eval_node(node.children[0], sheet))
            return -v if node.value == "-" else v
        if node.kind == "binary":
            op = node.value
            if op == ":":
                return self._eval_arg_values(node, sheet)
            left = self._eval_node(node.children[0], sheet)
            right = self._eval_node(node.children[1], sheet)
            if op == "&":
                return f"{'' if left is None else left}{'' if right is None else right}"
            if op in _COMPARE:
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    if op == "=":
                        return math.isclose(float(left), float(right), abs_tol=1e-9)
                    if op == "<>":
                        return not math.isclose(float(left), float(right), abs_tol=1e-9)
                return _COMPARE[op](left, right)
            ln, rn = self._to_num(left), self._to_num(right)
            if op == "+":
                return ln + rn
            if op == "-":
                return ln - rn
            if op == "*":
                return ln * rn
            if op == "/":
                if abs(rn) < 1e-15:
                    raise FormulaError("#DIV/0!")
                return ln / rn
            if op == "^":
                return ln**rn
        if node.kind == "call":
            fn = node.value
            if fn == "IFERROR":
                try:
                    return self._eval_node(node.children[0], sheet)
                except FormulaError:
                    return self._eval_node(node.children[1], sheet) if len(node.children) > 1 else ""
            if fn == "IF":
                cond = bool(self._eval_node(node.children[0], sheet))
                if cond:
                    return self._eval_node(node.children[1], sheet)
                return self._eval_node(node.children[2], sheet) if len(node.children) > 2 else False

            flat: list[Any] = []
            for ch in node.children:
                flat.extend(self._eval_arg_values(ch, sheet))
            nums = [
                float(x)
                for x in flat
                if isinstance(x, (int, float)) and not isinstance(x, bool)
            ]
            if fn == "SUM":
                return round(sum(nums), 8)
            if fn == "AVERAGE":
                if not nums:
                    raise FormulaError("#DIV/0!")
                return sum(nums) / len(nums)
            if fn == "MIN":
                return min(nums) if nums else 0.0
            if fn == "MAX":
                return max(nums) if nums else 0.0
            if fn == "COUNT":
                return len(nums)
            if fn == "ABS":
                return abs(self._to_num(flat[0]))
            if fn == "ROUND":
                digits = int(self._to_num(flat[1])) if len(flat) > 1 else 0
                return round(self._to_num(flat[0]), digits)
            if fn == "SUMIF" and len(node.children) >= 2:
                criteria_vals = self._eval_arg_values(node.children[0], sheet)
                criterion = self._eval_node(node.children[1], sheet)
                sum_vals = (
                    self._eval_arg_values(node.children[2], sheet)
                    if len(node.children) >= 3
                    else criteria_vals
                )
                total = 0.0
                for cv, sv in zip(criteria_vals, sum_vals):
                    if cv == criterion:
                        total += self._to_num(sv)
                return round(total, 8)
            raise FormulaError("#NAME?", f"unsupported function {fn}")
        raise FormulaError("#VALUE!", "unhandled AST node")
