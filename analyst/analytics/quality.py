"""Data quality checks. Pure pandas, no LLM: results are deterministic and testable."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

SEVERITY_WEIGHT = {"high": 15, "medium": 6, "low": 2}


@dataclass
class QualityIssue:
    column: str
    check: str
    severity: str  # high | medium | low
    detail: str
    affected_rows: int = 0


@dataclass
class QualityReport:
    table: str
    rows: int
    columns: int
    score: int
    issues: list[QualityIssue] = field(default_factory=list)
    column_stats: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_text(self, max_issues: int = 25) -> str:
        lines = [f"Data quality for '{self.table}': score {self.score}/100 ({self.rows:,} rows, {self.columns} columns)."]
        if not self.issues:
            lines.append("No issues found.")
        for issue in self.issues[:max_issues]:
            lines.append(f"- [{issue.severity}] {issue.column}: {issue.check}: {issue.detail}")
        if len(self.issues) > max_issues:
            lines.append(f"... and {len(self.issues) - max_issues} more.")
        return "\n".join(lines)


def apply_safe_fixes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fixes that cannot change the meaning of the data: drop exact duplicate rows and unify labels that
    differ only by case/whitespace (to the most frequent spelling). Outliers and negatives are left alone:
    whether they are errors is a business decision, so they are only reported."""
    out = df.drop_duplicates().reset_index(drop=True)
    notes: list[str] = []
    if len(out) < len(df):
        notes.append(f"Removed {len(df) - len(out)} exact duplicate row(s).")
    for col in out.columns:
        s = out[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        text = s.dropna().astype(str)
        if text.empty or text.nunique() > 200:
            continue
        norm = text.str.strip().str.lower()
        if norm.nunique() == text.nunique():
            continue
        canonical = text.groupby(norm).agg(lambda v: v.value_counts().index[0])
        fixed = s.map(lambda v, c=canonical: c.get(str(v).strip().lower(), v) if pd.notna(v) else v)
        changed = int((fixed != s).sum())
        if changed:
            out[col] = fixed
            notes.append(f"Unified {changed} '{col}' label(s) that differed only by case/spacing.")
    return out, notes


def _is_id_like(name: str, s: pd.Series) -> bool:
    return name.endswith("_id") or name == "id" or (s.nunique(dropna=True) == len(s.dropna()) and len(s) > 20)


def assess_quality(df: pd.DataFrame, table: str = "table") -> QualityReport:
    issues: list[QualityIssue] = []
    n = len(df)

    dup = int(df.duplicated().sum())
    if dup:
        issues.append(QualityIssue("(all)", "duplicate rows", "medium" if dup / max(n, 1) < 0.05 else "high",
                                   f"{dup} exact duplicate row(s).", dup))

    stats_rows = []
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        null_pct = nulls / n * 100 if n else 0.0
        distinct = int(s.nunique(dropna=True))
        stats_rows.append({"column": col, "dtype": str(s.dtype), "null_%": round(null_pct, 2),
                           "distinct": distinct, "example": next(iter(s.dropna().astype(str).head(1)), "")})

        if nulls:
            sev = "high" if null_pct > 20 else "medium" if null_pct > 2 else "low"
            issues.append(QualityIssue(col, "missing values", sev, f"{nulls} missing ({null_pct:.1f}%).", nulls))
        if distinct == 1 and n > 1:
            issues.append(QualityIssue(col, "constant column", "low", "Only one distinct value; carries no information."))

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = s.dropna()
            negatives = int((non_null < 0).sum())
            if negatives and (non_null >= 0).mean() > 0.97 and not _is_id_like(col, s):
                issues.append(QualityIssue(col, "unexpected negatives", "medium",
                                           f"{negatives} negative value(s) in a mostly non-negative column.", negatives))
            if len(non_null) >= 20:
                q1, q3 = non_null.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    extreme = int(((non_null > q3 + 3 * iqr) | (non_null < q1 - 3 * iqr)).sum())
                    if extreme:
                        issues.append(QualityIssue(col, "extreme outliers", "low",
                                                   f"{extreme} value(s) beyond 3x IQR fences "
                                                   f"[{q1 - 3 * iqr:,.2f}, {q3 + 3 * iqr:,.2f}].", extreme))
        elif pd.api.types.is_datetime64_any_dtype(s):
            future = int((s > pd.Timestamp.now() + pd.Timedelta(days=1)).sum())
            if future:
                issues.append(QualityIssue(col, "future dates", "medium", f"{future} date(s) are in the future.", future))
            ancient = int((s < pd.Timestamp("1900-01-01")).sum())
            if ancient:
                issues.append(QualityIssue(col, "implausible dates", "medium", f"{ancient} date(s) before 1900.", ancient))
        else:
            text = s.dropna().astype(str)
            if 1 < distinct <= 200 and len(text):
                normalized = text.str.strip().str.lower()
                if normalized.nunique() < distinct:
                    variants = pd.DataFrame({"raw": text, "norm": normalized}).groupby("norm")["raw"].unique()
                    clashing = variants[variants.map(len) > 1]
                    examples = [sorted(v) for v in clashing.head(3)]
                    # Rows that deviate from the most common spelling of their group.
                    canonical = text.groupby(normalized).agg(lambda v: v.value_counts().index[0])
                    in_clash = normalized.isin(clashing.index)
                    affected = int((text[in_clash] != normalized[in_clash].map(canonical)).sum())
                    issues.append(QualityIssue(col, "inconsistent labels", "medium",
                                               f"Same value written differently: {examples}.", affected))
            if distinct and len(text) > 50 and distinct / len(text) > 0.95 and not _is_id_like(col, s):
                issues.append(QualityIssue(col, "high cardinality text", "low",
                                           "Nearly every value is unique (free text or an identifier)."))

    severity_order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: (severity_order[i.severity], -i.affected_rows))
    penalty = sum(SEVERITY_WEIGHT[i.severity] for i in issues)
    score = max(0, 100 - penalty)
    return QualityReport(table=table, rows=n, columns=df.shape[1], score=score, issues=issues,
                         column_stats=pd.DataFrame(stats_rows))
