"""
ast_grammar.py: Bidirectional sqlglot AST Action Compiler (sql_to_actions)
and Decompiler (actions_to_sql).
Includes Action Space Definition, deterministic AST stack reconstruction,
and Foreign Key Auto-Join intent-weighted shortest-path BFS helper.
"""

import enum
from typing import List, Tuple, Any, Dict, Optional, Set
import sqlglot
from sqlglot import exp


class ActionType(enum.IntEnum):
    APPLY_RULE = 0
    PICK_SCHEMA = 1
    PICK_VALUE = 2


class Rule(enum.IntEnum):
    # Query Roots
    SELECT_QUERY = 0
    INSERT_QUERY = 1
    UPDATE_QUERY = 2
    DELETE_QUERY = 3
    CREATE_TABLE_QUERY = 4
    ALTER_TABLE_QUERY = 5
    DROP_TABLE_QUERY = 6
    TRUNCATE_QUERY = 7
    WITH_QUERY = 8
    UNION_QUERY = 9
    UNION_ALL_QUERY = 10
    INTERSECT_QUERY = 11
    EXCEPT_QUERY = 12
    BEGIN_QUERY = 13
    COMMIT_QUERY = 14
    ROLLBACK_QUERY = 15

    # Clauses
    CLAUSE_SELECT = 16
    CLAUSE_DISTINCT = 17
    CLAUSE_FROM = 18
    CLAUSE_JOIN = 19
    CLAUSE_WHERE = 20
    CLAUSE_GROUP_BY = 21
    CLAUSE_HAVING = 22
    CLAUSE_ORDER_BY = 23
    CLAUSE_LIMIT = 24
    CLAUSE_OFFSET = 25
    CLAUSE_SET = 26
    CLAUSE_VALUES = 27
    CLAUSE_COLUMNS = 28
    CTE_DEF = 29
    PARTITION_BY = 30

    # Join Kinds
    JOIN_INNER = 31
    JOIN_LEFT = 32
    JOIN_RIGHT = 33
    JOIN_FULL = 34
    JOIN_CROSS = 35

    # Ordering
    ORDER_ASC = 36
    ORDER_DESC = 37

    # Operators
    OP_EQ = 38
    OP_NEQ = 39
    OP_GT = 40
    OP_GTE = 41
    OP_LT = 42
    OP_LTE = 43
    OP_LIKE = 44
    OP_IN = 45
    OP_NOT_IN = 46
    OP_BETWEEN = 47
    OP_AND = 48
    OP_OR = 49
    OP_NOT = 50
    OP_IS_NULL = 51
    OP_IS_NOT_NULL = 52
    OP_EXISTS = 53

    # Aggregations
    FUNC_COUNT = 54
    FUNC_COUNT_STAR = 55
    FUNC_COUNT_DISTINCT = 56
    FUNC_SUM = 57
    FUNC_AVG = 58
    FUNC_MIN = 59
    FUNC_MAX = 60

    # Window Functions
    WINDOW_SPEC = 61
    FUNC_ROW_NUMBER = 62
    FUNC_RANK = 63
    FUNC_DENSE_RANK = 64
    FUNC_LEAD = 65
    FUNC_LAG = 66

    # Conditionals & Alias
    CASE_EXPR = 67
    WHEN_CLAUSE = 68
    ALIAS_EXPR = 69

    # DDL
    COL_DEF = 70
    TYPE_INT = 71
    TYPE_VARCHAR = 72
    TYPE_TEXT = 73
    TYPE_DECIMAL = 74
    TYPE_FLOAT = 75
    TYPE_DATE = 76
    TYPE_BOOLEAN = 77
    CONSTRAINT_PK = 78
    CONSTRAINT_FK = 79
    CONSTRAINT_NOT_NULL = 80
    CONSTRAINT_UNIQUE = 81
    ALTER_ADD_COL = 82
    ALTER_DROP_COL = 83

    # Delimiters & Specials
    STAR = 84
    END_LIST = 85
    EOS = 86
    ROOT = 87


NUM_RULES = len(Rule)

_PENALIZED_BRIDGE_TABLES = {"reviews", "logs", "audit", "audit_logs", "comments", "notes"}
_PREFERRED_JUNCTION_TABLES = {"order_items", "enrollments", "appointments", "prescriptions", "transactions"}


def score_join_path(
    joins: List[Tuple[str, str, str, str]],
    preferred_tables: Optional[Set[str]] = None,
    preferred_fk_cols: Optional[Set[str]] = None
) -> float:
    """
    Computes a semantic cost score for a multi-hop FK join path (lower is better).
    - Base cost: 2.0 per hop
    - Strongly prefers paths through tables explicitly mentioned in the question (-3.5)
    - Strongly prefers explicit FK columns when multiple FKs link two tables (-5.0)
    - Mildly prefers canonical junction tables like order_items / enrollments (-0.5)
    - Penalizes unmentioned side tables like reviews / logs / audit (+4.0)
    """
    preferred = {t.lower() for t in preferred_tables} if preferred_tables else set()
    pref_fks = {c.lower() for c in preferred_fk_cols} if preferred_fk_cols else set()
    cost = float(len(joins)) * 2.0
    if pref_fks:
        for t1, c1, t2, c2 in joins:
            if f"{t1.lower()}.{c1.lower()}" in pref_fks or f"{t2.lower()}.{c2.lower()}" in pref_fks:
                cost -= 5.0
    if len(joins) > 1:
        # Intermediate tables are the join endpoints between start and end
        intermediate = {joins[i][2].lower() for i in range(len(joins) - 1)}
        for t in intermediate:
            if t in preferred:
                cost -= 1.5
            elif t in _PENALIZED_BRIDGE_TABLES:
                cost += 4.0
            elif t in _PREFERRED_JUNCTION_TABLES:
                cost -= 0.5
    return cost


def bfs_shortest_path(
    graph: Dict[str, Any],
    start: str,
    end: str,
    preferred_tables: Optional[Set[str]] = None,
    preferred_fk_cols: Optional[Set[str]] = None
) -> Optional[List[Tuple[str, str, str, str]]]:
    """
    Finds the optimal foreign key join path between two tables using intent-weighted BFS.
    graph: {table_name: [(foreign_table, local_col, foreign_col), ...]}
    preferred_tables: set of table names explicitly mentioned in the natural language query.
    returns: list of (table1, col1, table2, col2) tuples defining join conditions.
    """
    start_clean = start.lower()
    end_clean = end.lower()
    if start_clean == end_clean:
        return []

    # Build deduplicated bidirectional adjacency list
    g_lower: Dict[str, List[Tuple[str, str, str]]] = {}
    seen_edges: Set[Tuple[str, str, str, str]] = set()

    def _add_edge(t1: str, c1: str, t2: str, c2: str):
        if (t1, c1, t2, c2) not in seen_edges:
            seen_edges.add((t1, c1, t2, c2))
            g_lower.setdefault(t1, []).append((t2, c1, c2))
        if (t2, c2, t1, c1) not in seen_edges:
            seen_edges.add((t2, c2, t1, c1))
            g_lower.setdefault(t2, []).append((t1, c2, c1))

    for k, v in graph.items():
        k_low = k.lower()
        if "." in k_low and isinstance(v, str) and "." in v:
            t1, c1 = k_low.split(".", 1)
            t2, c2 = v.lower().split(".", 1)
            _add_edge(t1, c1, t2, c2)
        elif isinstance(v, list):
            for item in v:
                if len(item) == 3:
                    nbr, c1, c2 = item
                    _add_edge(k_low, str(c1), str(nbr).lower(), str(c2))

    # Search for candidate paths up to depth 5
    queue = [[(start_clean, "", "")]]
    all_paths: List[List[Tuple[str, str, str, str]]] = []

    while queue:
        path = queue.pop(0)
        curr_table = path[-1][0]
        if curr_table == end_clean:
            joins = []
            for i in range(1, len(path)):
                prev_t = path[i - 1][0]
                nxt_t = path[i][0]
                c1 = path[i][1]
                c2 = path[i][2]
                joins.append((prev_t, c1, nxt_t, c2))
            all_paths.append(joins)
            if len(all_paths) >= 16:
                break
            continue

        if len(path) > 5:
            continue

        visited_in_path = {p[0] for p in path}
        for neighbor, c1, c2 in g_lower.get(curr_table, []):
            if neighbor not in visited_in_path:
                new_path = list(path)
                new_path.append((neighbor, c1, c2))
                queue.append(new_path)

    if not all_paths:
        return None

    all_paths.sort(key=lambda joins: (score_join_path(joins, preferred_tables, preferred_fk_cols=preferred_fk_cols), len(joins)))
    return all_paths[0]


def find_schema_idx(item: str, schema_list: List[str]) -> int:
    """Finds exact or fuzzy matching schema index in schema_list."""
    item_clean = item.lower().replace('"', '').replace('`', '')
    for idx, s in enumerate(schema_list):
        if s.lower() == item_clean:
            return idx

    for idx, s in enumerate(schema_list):
        s_clean = s.lower()
        if "." in s_clean and s_clean.split(".", 1)[1] == item_clean:
            return idx
        if "." in item_clean and item_clean.split(".", 1)[1] == s_clean:
            return idx

    for idx, s in enumerate(schema_list):
        s_clean = s.lower()
        if s_clean.endswith(f".{item_clean}") or item_clean.endswith(f".{s_clean}"):
            return idx

    return 0


def find_val_idx(val: Any, values: List[Any]) -> int:
    """Finds exact or numeric matching value index in values list."""
    val_clean = str(val).strip("'\"")
    for idx, v in enumerate(values):
        if str(v).strip("'\"") == val_clean:
            return idx

    try:
        val_num = float(val)
        for idx, v in enumerate(values):
            try:
                if float(v) == val_num:
                    return idx
            except (ValueError, TypeError):
                continue
    except (ValueError, TypeError):
        pass

    return 0


class ActionCompiler:
    """Compiles a parsed sqlglot AST into (ActionType, TargetID) sequence with parent tracking."""
    def __init__(self, schema_list: List[str], values: List[Any]):
        self.schema_list = schema_list
        self.values = values
        self.actions: List[Tuple[int, int]] = []
        self.parents: List[int] = []
        self.aliases: Dict[str, str] = {}

    def emit(self, action_type: ActionType, target_id: int, parent_rule: int):
        self.actions.append((int(action_type), int(target_id)))
        self.parents.append(parent_rule)

    def resolve_col_schema(self, node: exp.Column) -> int:
        tbl = node.table
        col = node.name
        if tbl and tbl in self.aliases:
            tbl = self.aliases[tbl]
        col_str = f"{tbl}.{col}" if tbl else col
        return find_schema_idx(col_str, self.schema_list)

    def extract_aliases(self, node: exp.Expression):
        if isinstance(node, exp.Select):
            if node.args.get("from_") and node.args["from_"].this:
                f_table = node.args["from_"].this
                if hasattr(f_table, "alias") and f_table.alias:
                    self.aliases[f_table.alias] = f_table.name
            if node.args.get("joins"):
                for j in node.args["joins"]:
                    if hasattr(j.this, "alias") and j.this.alias:
                        self.aliases[j.this.alias] = j.this.name

    def compile(self, ast: exp.Expression) -> Tuple[List[Tuple[int, int]], List[int]]:
        self.extract_aliases(ast)
        self.compile_query(ast, Rule.ROOT)
        return self.actions, self.parents

    def compile_query(self, node: exp.Expression, parent: int):
        if isinstance(node, exp.Select):
            if node.args.get("with_"):
                self.emit(ActionType.APPLY_RULE, Rule.WITH_QUERY, parent)
                with_node = node.args["with_"]
                for cte in with_node.expressions:
                    self.emit(ActionType.APPLY_RULE, Rule.CTE_DEF, Rule.WITH_QUERY)
                    cte_name = cte.alias
                    self.emit(ActionType.PICK_SCHEMA, find_schema_idx(cte_name, self.schema_list), Rule.CTE_DEF)
                    self.compile_query(cte.this, Rule.CTE_DEF)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.WITH_QUERY)
                node_copy = node.copy()
                node_copy.set("with_", None)
                self.compile_query(node_copy, Rule.WITH_QUERY)
                self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.WITH_QUERY)
                return

            self.emit(ActionType.APPLY_RULE, Rule.SELECT_QUERY, parent)
            if node.args.get("distinct"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_DISTINCT, Rule.SELECT_QUERY)

            self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_SELECT, Rule.SELECT_QUERY)
            for e in node.expressions:
                self.compile_expr(e, Rule.CLAUSE_SELECT)
            self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_SELECT)

            if node.args.get("from_") and node.args["from_"].this:
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_FROM, Rule.SELECT_QUERY)
                from_tbl = node.args["from_"].this.name
                self.emit(ActionType.PICK_SCHEMA, find_schema_idx(from_tbl, self.schema_list), Rule.CLAUSE_FROM)

            if node.args.get("joins"):
                for j in node.args["joins"]:
                    self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_JOIN, Rule.SELECT_QUERY)
                    kind = str(j.args.get("kind", "INNER")).upper()
                    if "LEFT" in kind:
                        self.emit(ActionType.APPLY_RULE, Rule.JOIN_LEFT, Rule.CLAUSE_JOIN)
                    elif "RIGHT" in kind:
                        self.emit(ActionType.APPLY_RULE, Rule.JOIN_RIGHT, Rule.CLAUSE_JOIN)
                    elif "FULL" in kind:
                        self.emit(ActionType.APPLY_RULE, Rule.JOIN_FULL, Rule.CLAUSE_JOIN)
                    elif "CROSS" in kind:
                        self.emit(ActionType.APPLY_RULE, Rule.JOIN_CROSS, Rule.CLAUSE_JOIN)
                    else:
                        self.emit(ActionType.APPLY_RULE, Rule.JOIN_INNER, Rule.CLAUSE_JOIN)

                    self.emit(ActionType.PICK_SCHEMA, find_schema_idx(j.this.name, self.schema_list), Rule.CLAUSE_JOIN)
                    if j.args.get("on"):
                        self.compile_expr(j.args["on"], Rule.CLAUSE_JOIN)
                    self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_JOIN)

            if node.args.get("where"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_WHERE, Rule.SELECT_QUERY)
                self.compile_expr(node.args["where"].this, Rule.CLAUSE_WHERE)

            if node.args.get("group"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_GROUP_BY, Rule.SELECT_QUERY)
                for g in node.args["group"].expressions:
                    self.compile_expr(g, Rule.CLAUSE_GROUP_BY)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_GROUP_BY)

            if node.args.get("having"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_HAVING, Rule.SELECT_QUERY)
                self.compile_expr(node.args["having"].this, Rule.CLAUSE_HAVING)

            if node.args.get("order"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_ORDER_BY, Rule.SELECT_QUERY)
                for o in node.args["order"].expressions:
                    if o.args.get("desc"):
                        self.emit(ActionType.APPLY_RULE, Rule.ORDER_DESC, Rule.CLAUSE_ORDER_BY)
                    else:
                        self.emit(ActionType.APPLY_RULE, Rule.ORDER_ASC, Rule.CLAUSE_ORDER_BY)
                    self.compile_expr(o.this, Rule.CLAUSE_ORDER_BY)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_ORDER_BY)

            if node.args.get("limit"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_LIMIT, Rule.SELECT_QUERY)
                self.compile_expr(node.args["limit"].expression, Rule.CLAUSE_LIMIT)

            if node.args.get("offset"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_OFFSET, Rule.SELECT_QUERY)
                self.compile_expr(node.args["offset"].expression, Rule.CLAUSE_OFFSET)

            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.SELECT_QUERY)

        elif isinstance(node, exp.Insert):
            self.emit(ActionType.APPLY_RULE, Rule.INSERT_QUERY, parent)
            tbl = node.this.this.name if isinstance(node.this, exp.Schema) else node.this.name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.INSERT_QUERY)
            if isinstance(node.this, exp.Schema):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_COLUMNS, Rule.INSERT_QUERY)
                for c in node.this.expressions:
                    self.emit(ActionType.PICK_SCHEMA, find_schema_idx(f"{tbl}.{c.name}", self.schema_list), Rule.CLAUSE_COLUMNS)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_COLUMNS)
            if node.expression and isinstance(node.expression, exp.Values):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_VALUES, Rule.INSERT_QUERY)
                for v in node.expression.expressions[0].expressions:
                    self.compile_expr(v, Rule.CLAUSE_VALUES)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_VALUES)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.INSERT_QUERY)

        elif isinstance(node, exp.Update):
            self.emit(ActionType.APPLY_RULE, Rule.UPDATE_QUERY, parent)
            tbl = node.this.name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.UPDATE_QUERY)
            self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_SET, Rule.UPDATE_QUERY)
            for eq in node.expressions:
                self.emit(ActionType.PICK_SCHEMA, find_schema_idx(f"{tbl}.{eq.this.name}", self.schema_list), Rule.CLAUSE_SET)
                self.compile_expr(eq.expression, Rule.CLAUSE_SET)
            self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_SET)
            if node.args.get("where"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_WHERE, Rule.UPDATE_QUERY)
                self.compile_expr(node.args["where"].this, Rule.CLAUSE_WHERE)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.UPDATE_QUERY)

        elif isinstance(node, exp.Delete):
            self.emit(ActionType.APPLY_RULE, Rule.DELETE_QUERY, parent)
            tbl = node.this.name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.DELETE_QUERY)
            if node.args.get("where"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_WHERE, Rule.DELETE_QUERY)
                self.compile_expr(node.args["where"].this, Rule.CLAUSE_WHERE)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.DELETE_QUERY)

        elif isinstance(node, exp.Create):
            self.emit(ActionType.APPLY_RULE, Rule.CREATE_TABLE_QUERY, parent)
            tbl = node.this.this.name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.CREATE_TABLE_QUERY)
            for col_def in node.this.expressions:
                self.emit(ActionType.APPLY_RULE, Rule.COL_DEF, Rule.CREATE_TABLE_QUERY)
                c_name = col_def.this.name
                self.emit(ActionType.PICK_SCHEMA, find_schema_idx(f"{tbl}.{c_name}", self.schema_list), Rule.COL_DEF)
                dt_str = str(col_def.kind.this).upper()
                if "INT" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_INT, Rule.COL_DEF)
                elif "VARCHAR" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_VARCHAR, Rule.COL_DEF)
                elif "TEXT" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_TEXT, Rule.COL_DEF)
                elif "DECIMAL" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_DECIMAL, Rule.COL_DEF)
                elif "FLOAT" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_FLOAT, Rule.COL_DEF)
                elif "DATE" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_DATE, Rule.COL_DEF)
                elif "BOOL" in dt_str:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_BOOLEAN, Rule.COL_DEF)
                else:
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_VARCHAR, Rule.COL_DEF)

                if col_def.constraints:
                    for c in col_def.constraints:
                        if isinstance(c.kind, exp.PrimaryKeyColumnConstraint):
                            self.emit(ActionType.APPLY_RULE, Rule.CONSTRAINT_PK, Rule.COL_DEF)
                        elif isinstance(c.kind, exp.UniqueColumnConstraint):
                            self.emit(ActionType.APPLY_RULE, Rule.CONSTRAINT_UNIQUE, Rule.COL_DEF)
                        elif isinstance(c.kind, exp.NotNullColumnConstraint):
                            self.emit(ActionType.APPLY_RULE, Rule.CONSTRAINT_NOT_NULL, Rule.COL_DEF)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.COL_DEF)
            self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CREATE_TABLE_QUERY)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.CREATE_TABLE_QUERY)

        elif isinstance(node, exp.Alter):
            self.emit(ActionType.APPLY_RULE, Rule.ALTER_TABLE_QUERY, parent)
            tbl = node.this.name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.ALTER_TABLE_QUERY)
            for act in node.args.get("actions", []):
                if isinstance(act, exp.ColumnDef):
                    self.emit(ActionType.APPLY_RULE, Rule.ALTER_ADD_COL, Rule.ALTER_TABLE_QUERY)
                    c_name = act.this.name
                    self.emit(ActionType.PICK_SCHEMA, find_schema_idx(f"{tbl}.{c_name}", self.schema_list), Rule.ALTER_ADD_COL)
                    self.emit(ActionType.APPLY_RULE, Rule.TYPE_VARCHAR, Rule.ALTER_ADD_COL)
                elif isinstance(act, exp.Drop):
                    self.emit(ActionType.APPLY_RULE, Rule.ALTER_DROP_COL, Rule.ALTER_TABLE_QUERY)
                    c_name = act.this.name
                    self.emit(ActionType.PICK_SCHEMA, find_schema_idx(f"{tbl}.{c_name}", self.schema_list), Rule.ALTER_DROP_COL)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.ALTER_TABLE_QUERY)

        elif isinstance(node, exp.Drop):
            self.emit(ActionType.APPLY_RULE, Rule.DROP_TABLE_QUERY, parent)
            tbl = node.this.name if node.this else node.args["tables"][0].name
            self.emit(ActionType.PICK_SCHEMA, find_schema_idx(tbl, self.schema_list), Rule.DROP_TABLE_QUERY)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.DROP_TABLE_QUERY)

        elif isinstance(node, exp.Union):
            is_distinct = node.args.get("distinct", True)
            u_rule = Rule.UNION_QUERY if is_distinct else Rule.UNION_ALL_QUERY
            self.emit(ActionType.APPLY_RULE, u_rule, parent)
            self.compile_query(node.this, u_rule)
            self.compile_query(node.expression, u_rule)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, u_rule)

        elif isinstance(node, exp.Intersect):
            self.emit(ActionType.APPLY_RULE, Rule.INTERSECT_QUERY, parent)
            self.compile_query(node.this, Rule.INTERSECT_QUERY)
            self.compile_query(node.expression, Rule.INTERSECT_QUERY)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.INTERSECT_QUERY)

        elif isinstance(node, exp.Except):
            self.emit(ActionType.APPLY_RULE, Rule.EXCEPT_QUERY, parent)
            self.compile_query(node.this, Rule.EXCEPT_QUERY)
            self.compile_query(node.expression, Rule.EXCEPT_QUERY)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.EXCEPT_QUERY)

        elif isinstance(node, exp.Transaction):
            self.emit(ActionType.APPLY_RULE, Rule.BEGIN_QUERY, parent)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.BEGIN_QUERY)

        elif isinstance(node, exp.Commit):
            self.emit(ActionType.APPLY_RULE, Rule.COMMIT_QUERY, parent)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.COMMIT_QUERY)

        elif isinstance(node, exp.Rollback):
            self.emit(ActionType.APPLY_RULE, Rule.ROLLBACK_QUERY, parent)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.ROLLBACK_QUERY)

        else:
            self.emit(ActionType.APPLY_RULE, Rule.SELECT_QUERY, parent)
            self.emit(ActionType.APPLY_RULE, Rule.EOS, Rule.SELECT_QUERY)

    def compile_expr(self, node: exp.Expression, parent: int):
        if isinstance(node, exp.Column):
            schema_idx = self.resolve_col_schema(node)
            self.emit(ActionType.PICK_SCHEMA, schema_idx, parent)

        elif isinstance(node, exp.Literal):
            self.emit(ActionType.PICK_VALUE, find_val_idx(node.this, self.values), parent)

        elif isinstance(node, exp.Star):
            self.emit(ActionType.APPLY_RULE, Rule.STAR, parent)

        elif isinstance(node, exp.Alias):
            self.compile_expr(node.this, parent)

        elif isinstance(node, exp.Is) and isinstance(node.expression, exp.Null):
            self.emit(ActionType.APPLY_RULE, Rule.OP_IS_NULL, parent)
            self.compile_expr(node.this, Rule.OP_IS_NULL)

        elif isinstance(node, exp.Not):
            if isinstance(node.this, exp.Is) and isinstance(node.this.expression, exp.Null):
                self.emit(ActionType.APPLY_RULE, Rule.OP_IS_NOT_NULL, parent)
                self.compile_expr(node.this.this, Rule.OP_IS_NOT_NULL)
            else:
                self.emit(ActionType.APPLY_RULE, Rule.OP_NOT, parent)
                self.compile_expr(node.this, Rule.OP_NOT)

        elif isinstance(node, exp.EQ):
            self.emit(ActionType.APPLY_RULE, Rule.OP_EQ, parent)
            self.compile_expr(node.this, Rule.OP_EQ)
            self.compile_expr(node.expression, Rule.OP_EQ)
        elif isinstance(node, exp.NEQ):
            self.emit(ActionType.APPLY_RULE, Rule.OP_NEQ, parent)
            self.compile_expr(node.this, Rule.OP_NEQ)
            self.compile_expr(node.expression, Rule.OP_NEQ)
        elif isinstance(node, exp.GT):
            self.emit(ActionType.APPLY_RULE, Rule.OP_GT, parent)
            self.compile_expr(node.this, Rule.OP_GT)
            self.compile_expr(node.expression, Rule.OP_GT)
        elif isinstance(node, exp.GTE):
            self.emit(ActionType.APPLY_RULE, Rule.OP_GTE, parent)
            self.compile_expr(node.this, Rule.OP_GTE)
            self.compile_expr(node.expression, Rule.OP_GTE)
        elif isinstance(node, exp.LT):
            self.emit(ActionType.APPLY_RULE, Rule.OP_LT, parent)
            self.compile_expr(node.this, Rule.OP_LT)
            self.compile_expr(node.expression, Rule.OP_LT)
        elif isinstance(node, exp.LTE):
            self.emit(ActionType.APPLY_RULE, Rule.OP_LTE, parent)
            self.compile_expr(node.this, Rule.OP_LTE)
            self.compile_expr(node.expression, Rule.OP_LTE)
        elif isinstance(node, exp.Like):
            self.emit(ActionType.APPLY_RULE, Rule.OP_LIKE, parent)
            self.compile_expr(node.this, Rule.OP_LIKE)
            self.compile_expr(node.expression, Rule.OP_LIKE)
        elif isinstance(node, exp.And):
            self.emit(ActionType.APPLY_RULE, Rule.OP_AND, parent)
            self.compile_expr(node.this, Rule.OP_AND)
            self.compile_expr(node.expression, Rule.OP_AND)
        elif isinstance(node, exp.Or):
            self.emit(ActionType.APPLY_RULE, Rule.OP_OR, parent)
            self.compile_expr(node.this, Rule.OP_OR)
            self.compile_expr(node.expression, Rule.OP_OR)
        elif isinstance(node, exp.Between):
            self.emit(ActionType.APPLY_RULE, Rule.OP_BETWEEN, parent)
            self.compile_expr(node.this, Rule.OP_BETWEEN)
            self.compile_expr(node.args["low"], Rule.OP_BETWEEN)
            self.compile_expr(node.args["high"], Rule.OP_BETWEEN)
        elif isinstance(node, exp.In):
            self.emit(ActionType.APPLY_RULE, Rule.OP_IN, parent)
            self.compile_expr(node.this, Rule.OP_IN)
            if node.args.get("query"):
                self.compile_query(node.args["query"], Rule.OP_IN)
            else:
                for item in node.expressions:
                    self.compile_expr(item, Rule.OP_IN)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.OP_IN)

        elif isinstance(node, exp.Count):
            if isinstance(node.this, exp.Star):
                self.emit(ActionType.APPLY_RULE, Rule.FUNC_COUNT_STAR, parent)
            elif node.args.get("distinct"):
                self.emit(ActionType.APPLY_RULE, Rule.FUNC_COUNT_DISTINCT, parent)
                self.compile_expr(node.this, Rule.FUNC_COUNT_DISTINCT)
            else:
                self.emit(ActionType.APPLY_RULE, Rule.FUNC_COUNT, parent)
                self.compile_expr(node.this, Rule.FUNC_COUNT)
        elif isinstance(node, exp.Sum):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_SUM, parent)
            self.compile_expr(node.this, Rule.FUNC_SUM)
        elif isinstance(node, exp.Avg):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_AVG, parent)
            self.compile_expr(node.this, Rule.FUNC_AVG)
        elif isinstance(node, exp.Min):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_MIN, parent)
            self.compile_expr(node.this, Rule.FUNC_MIN)
        elif isinstance(node, exp.Max):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_MAX, parent)
            self.compile_expr(node.this, Rule.FUNC_MAX)

        elif isinstance(node, exp.Window):
            self.emit(ActionType.APPLY_RULE, Rule.WINDOW_SPEC, parent)
            self.compile_expr(node.this, Rule.WINDOW_SPEC)
            if node.args.get("partition_by"):
                self.emit(ActionType.APPLY_RULE, Rule.PARTITION_BY, Rule.WINDOW_SPEC)
                for p in node.args["partition_by"]:
                    self.compile_expr(p, Rule.PARTITION_BY)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.PARTITION_BY)
            if node.args.get("order"):
                self.emit(ActionType.APPLY_RULE, Rule.CLAUSE_ORDER_BY, Rule.WINDOW_SPEC)
                for o in node.args["order"].expressions:
                    if o.args.get("desc"):
                        self.emit(ActionType.APPLY_RULE, Rule.ORDER_DESC, Rule.CLAUSE_ORDER_BY)
                    else:
                        self.emit(ActionType.APPLY_RULE, Rule.ORDER_ASC, Rule.CLAUSE_ORDER_BY)
                    self.compile_expr(o.this, Rule.CLAUSE_ORDER_BY)
                self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CLAUSE_ORDER_BY)

        elif isinstance(node, exp.RowNumber):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_ROW_NUMBER, parent)
        elif isinstance(node, exp.Rank):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_RANK, parent)
        elif isinstance(node, exp.DenseRank):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_DENSE_RANK, parent)
        elif isinstance(node, exp.Lead):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_LEAD, parent)
            self.compile_expr(node.this, Rule.FUNC_LEAD)
        elif isinstance(node, exp.Lag):
            self.emit(ActionType.APPLY_RULE, Rule.FUNC_LAG, parent)
            self.compile_expr(node.this, Rule.FUNC_LAG)

        elif isinstance(node, exp.Case):
            self.emit(ActionType.APPLY_RULE, Rule.CASE_EXPR, parent)
            for if_c in node.args.get("ifs", []):
                self.emit(ActionType.APPLY_RULE, Rule.WHEN_CLAUSE, Rule.CASE_EXPR)
                self.compile_expr(if_c.this, Rule.WHEN_CLAUSE)
                self.compile_expr(if_c.args["true"], Rule.WHEN_CLAUSE)
            self.emit(ActionType.APPLY_RULE, Rule.END_LIST, Rule.CASE_EXPR)
            if node.args.get("default"):
                self.compile_expr(node.args["default"], Rule.CASE_EXPR)

        else:
            self.emit(ActionType.APPLY_RULE, Rule.STAR, parent)


class ActionStream:
    """Stream wrapper for step-by-step action consumption during decompilation."""
    def __init__(self, actions: List[Tuple[int, int]]):
        self.actions = actions
        self.pos = 0

    def has_next(self) -> bool:
        return self.pos < len(self.actions)

    def peek(self) -> Optional[Tuple[int, int]]:
        if self.pos < len(self.actions):
            return self.actions[self.pos]
        return None

    def next(self) -> Tuple[int, int]:
        if self.pos >= len(self.actions):
            raise IndexError("Unexpected end of action stream")
        act = self.actions[self.pos]
        self.pos += 1
        return act

    def match_rule(self, rule: Rule) -> bool:
        peek = self.peek()
        if peek and peek[0] == ActionType.APPLY_RULE and peek[1] == rule:
            self.next()
            return True
        return False

    def check_rule(self, rule: Rule) -> bool:
        peek = self.peek()
        return bool(peek and peek[0] == ActionType.APPLY_RULE and peek[1] == rule)


class ActionDecompiler:
    """Decompiles an action sequence into a 100% syntactically valid sqlglot Expression tree."""
    def __init__(
        self,
        actions: List[Tuple[int, int]],
        schema_list: List[str],
        values: List[Any],
        foreign_keys: Optional[Dict] = None,
        preferred_tables: Optional[Set[str]] = None,
        preferred_fk_cols: Optional[Set[str]] = None
    ):
        self.stream = ActionStream(actions)
        self.schema_list = schema_list
        self.values = values
        self.foreign_keys = foreign_keys or {}
        self.preferred_tables = {t.lower() for t in preferred_tables} if preferred_tables else set()
        self.preferred_fk_cols = {c.lower() for c in preferred_fk_cols} if preferred_fk_cols else set()

    def decompile(self) -> str:
        if not self.stream.has_next():
            return ""
        expr = self.build_query()
        if expr is None:
            return ""
        return expr.sql()

    def get_schema(self) -> str:
        act = self.stream.next()
        if act[0] == ActionType.PICK_SCHEMA and act[1] < len(self.schema_list):
            return self.schema_list[act[1]]
        return "col"

    def get_value(self) -> Any:
        act = self.stream.next()
        if act[0] == ActionType.PICK_VALUE and act[1] < len(self.values):
            return self.values[act[1]]
        return 0

    def build_query(self) -> exp.Expression:
        if not self.stream.has_next():
            return exp.Select()

        peek = self.stream.peek()
        if peek[0] != ActionType.APPLY_RULE:
            return exp.Select()

        rule = Rule(self.stream.next()[1])

        if rule == Rule.WITH_QUERY:
            cte_defs = []
            while self.stream.match_rule(Rule.CTE_DEF):
                alias_name = self.get_schema()
                cte_query = self.build_query()
                cte_defs.append(exp.CTE(this=cte_query, alias=exp.TableAlias(this=exp.to_identifier(alias_name))))
            self.stream.match_rule(Rule.END_LIST)
            main_q = self.build_query()
            main_q.set("with_", exp.With(expressions=cte_defs))
            self.stream.match_rule(Rule.EOS)
            return main_q

        elif rule == Rule.SELECT_QUERY:
            sel = exp.Select()
            if self.stream.match_rule(Rule.CLAUSE_DISTINCT):
                sel.set("distinct", exp.Distinct())

            if self.stream.match_rule(Rule.CLAUSE_SELECT):
                exprs = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    exprs.append(self.build_expr())
                sel.set("expressions", exprs)

            from_tbl = None
            if self.stream.match_rule(Rule.CLAUSE_FROM):
                from_tbl = self.get_schema()
                sel = sel.from_(from_tbl)

            already_joined: List[str] = [from_tbl.lower()] if from_tbl else []
            already_joined_set: Set[str] = set(already_joined)

            while self.stream.match_rule(Rule.CLAUSE_JOIN):
                j_kind_rule = self.stream.next()[1] if self.stream.has_next() else Rule.JOIN_INNER
                j_table = self.get_schema()
                kind_str = "INNER"
                if j_kind_rule == Rule.JOIN_LEFT:
                    kind_str = "LEFT"
                elif j_kind_rule == Rule.JOIN_RIGHT:
                    kind_str = "RIGHT"
                elif j_kind_rule == Rule.JOIN_FULL:
                    kind_str = "FULL"
                elif j_kind_rule == Rule.JOIN_CROSS:
                    kind_str = "CROSS"

                on_cond = None
                if not self.stream.check_rule(Rule.END_LIST):
                    on_cond = self.build_expr()
                self.stream.match_rule(Rule.END_LIST)

                if j_table.lower() in already_joined_set and on_cond is None:
                    continue

                # Auto-join via intent-weighted BFS across ALL already-joined tables (ordered deterministically)
                if on_cond is None and from_tbl and self.foreign_keys:
                    best_path = None
                    best_cost = float("inf")
                    for candidate_from in already_joined:
                        p = bfs_shortest_path(
                            self.foreign_keys,
                            candidate_from,
                            j_table,
                            preferred_tables=self.preferred_tables,
                            preferred_fk_cols=self.preferred_fk_cols
                        )
                        if p:
                            p_cost = score_join_path(p, self.preferred_tables, preferred_fk_cols=self.preferred_fk_cols)
                            if p_cost < best_cost or (p_cost == best_cost and (best_path is None or len(p) < len(best_path))):
                                best_cost = p_cost
                                best_path = p
                    if best_path:
                        for t1, c1, t2, c2 in best_path:
                            t_new = t2 if t1.lower() in already_joined_set else (t1 if t2.lower() in already_joined_set else t2)
                            if t_new.lower() in already_joined_set:
                                continue
                            hop_on = exp.EQ(this=exp.to_column(f"{t1}.{c1}"), expression=exp.to_column(f"{t2}.{c2}"))
                            sel = sel.join(t_new, on=hop_on, join_type=kind_str)
                            already_joined.append(t_new.lower())
                            already_joined_set.add(t_new.lower())
                        continue
                    else:
                        if j_table.lower() not in already_joined_set:
                            sel = sel.join(j_table, on=on_cond, join_type=kind_str)
                            already_joined.append(j_table.lower())
                            already_joined_set.add(j_table.lower())
                else:
                    if j_table.lower() not in already_joined_set or on_cond is not None:
                        sel = sel.join(j_table, on=on_cond, join_type=kind_str)
                        if j_table.lower() not in already_joined_set:
                            already_joined.append(j_table.lower())
                            already_joined_set.add(j_table.lower())

            if self.stream.match_rule(Rule.CLAUSE_WHERE):
                w_cond = self.build_expr()
                sel = sel.where(w_cond)

            if self.stream.match_rule(Rule.CLAUSE_GROUP_BY):
                g_exprs = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    g_exprs.append(self.build_expr())
                sel = sel.group_by(*g_exprs)

            if self.stream.match_rule(Rule.CLAUSE_HAVING):
                h_cond = self.build_expr()
                sel = sel.having(h_cond)

            if self.stream.match_rule(Rule.CLAUSE_ORDER_BY):
                o_exprs = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    is_desc = False
                    if self.stream.match_rule(Rule.ORDER_DESC):
                        is_desc = True
                    else:
                        self.stream.match_rule(Rule.ORDER_ASC)
                    o_inner = self.build_expr()
                    o_exprs.append(exp.Ordered(this=o_inner, desc=is_desc))
                sel.set("order", exp.Order(expressions=o_exprs))

            if self.stream.match_rule(Rule.CLAUSE_LIMIT):
                lim_expr = self.build_expr()
                sel = sel.limit(lim_expr)

            if self.stream.match_rule(Rule.CLAUSE_OFFSET):
                off_expr = self.build_expr()
                sel = sel.offset(off_expr)

            self.stream.match_rule(Rule.EOS)
            return sel

        elif rule == Rule.INSERT_QUERY:
            tbl = self.get_schema()
            cols = []
            if self.stream.match_rule(Rule.CLAUSE_COLUMNS):
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    col_str = self.get_schema()
                    cols.append(exp.to_identifier(col_str.split('.')[-1]))

            vals = []
            if self.stream.match_rule(Rule.CLAUSE_VALUES):
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    vals.append(self.build_expr())

            self.stream.match_rule(Rule.EOS)
            table_node = exp.to_table(tbl)
            schema_node = exp.Schema(this=table_node, expressions=cols) if cols else table_node
            return exp.Insert(this=schema_node, expression=exp.Values(expressions=[exp.Tuple(expressions=vals)]))

        elif rule == Rule.UPDATE_QUERY:
            tbl = self.get_schema()
            eqs = []
            if self.stream.match_rule(Rule.CLAUSE_SET):
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    col_str = self.get_schema()
                    val_expr = self.build_expr()
                    eqs.append(exp.EQ(this=exp.to_column(col_str.split('.')[-1]), expression=val_expr))
            w_cond = None
            if self.stream.match_rule(Rule.CLAUSE_WHERE):
                w_cond = self.build_expr()
            self.stream.match_rule(Rule.EOS)
            return exp.Update(this=exp.to_table(tbl), expressions=eqs, where=exp.Where(this=w_cond) if w_cond else None)

        elif rule == Rule.DELETE_QUERY:
            tbl = self.get_schema()
            w_cond = None
            if self.stream.match_rule(Rule.CLAUSE_WHERE):
                w_cond = self.build_expr()
            self.stream.match_rule(Rule.EOS)
            return exp.Delete(this=exp.to_table(tbl), where=exp.Where(this=w_cond) if w_cond else None)

        elif rule == Rule.CREATE_TABLE_QUERY:
            tbl = self.get_schema()
            col_defs = []
            while self.stream.match_rule(Rule.COL_DEF):
                c_name = self.get_schema().split('.')[-1]
                dt_rule = self.stream.next()[1] if self.stream.has_next() else Rule.TYPE_VARCHAR
                dt_map = {
                    Rule.TYPE_INT: exp.DataType.build("INT"),
                    Rule.TYPE_VARCHAR: exp.DataType.build("VARCHAR(255)"),
                    Rule.TYPE_TEXT: exp.DataType.build("TEXT"),
                    Rule.TYPE_DECIMAL: exp.DataType.build("DECIMAL"),
                    Rule.TYPE_FLOAT: exp.DataType.build("FLOAT"),
                    Rule.TYPE_DATE: exp.DataType.build("DATE"),
                    Rule.TYPE_BOOLEAN: exp.DataType.build("BOOLEAN"),
                }
                dt = dt_map.get(dt_rule, exp.DataType.build("VARCHAR(255)"))
                constraints = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    c_act = self.stream.next()
                    if c_act[0] == ActionType.APPLY_RULE:
                        c_rule = c_act[1]
                        if c_rule == Rule.CONSTRAINT_PK:
                            constraints.append(exp.ColumnConstraint(kind=exp.PrimaryKeyColumnConstraint()))
                        elif c_rule == Rule.CONSTRAINT_UNIQUE:
                            constraints.append(exp.ColumnConstraint(kind=exp.UniqueColumnConstraint()))
                        elif c_rule == Rule.CONSTRAINT_NOT_NULL:
                            constraints.append(exp.ColumnConstraint(kind=exp.NotNullColumnConstraint()))
                col_defs.append(exp.ColumnDef(this=exp.to_identifier(c_name), kind=dt, constraints=constraints))
            self.stream.match_rule(Rule.END_LIST)
            self.stream.match_rule(Rule.EOS)
            return exp.Create(this=exp.Schema(this=exp.to_table(tbl), expressions=col_defs), kind="TABLE")

        elif rule == Rule.ALTER_TABLE_QUERY:
            tbl = self.get_schema()
            actions = []
            if self.stream.match_rule(Rule.ALTER_ADD_COL):
                c_name = self.get_schema().split('.')[-1]
                dt_rule = self.stream.next()[1] if self.stream.has_next() else Rule.TYPE_VARCHAR
                actions.append(exp.ColumnDef(this=exp.to_identifier(c_name), kind=exp.DataType.build("VARCHAR(255)")))
            elif self.stream.match_rule(Rule.ALTER_DROP_COL):
                c_name = self.get_schema().split('.')[-1]
                actions.append(exp.Drop(this=exp.to_identifier(c_name)))
            self.stream.match_rule(Rule.EOS)
            return exp.Alter(this=exp.to_table(tbl), kind="TABLE", actions=actions)

        elif rule == Rule.DROP_TABLE_QUERY:
            tbl = self.get_schema()
            self.stream.match_rule(Rule.EOS)
            return exp.Drop(tables=[exp.to_table(tbl)], kind="TABLE")

        elif rule == Rule.TRUNCATE_QUERY:
            tbl = self.get_schema()
            self.stream.match_rule(Rule.EOS)
            return sqlglot.parse_one(f"TRUNCATE TABLE {tbl}")

        elif rule in (Rule.UNION_QUERY, Rule.UNION_ALL_QUERY):
            left = self.build_query()
            right = self.build_query()
            self.stream.match_rule(Rule.EOS)
            return exp.Union(this=left, expression=right, distinct=(rule == Rule.UNION_QUERY))

        elif rule == Rule.INTERSECT_QUERY:
            left = self.build_query()
            right = self.build_query()
            self.stream.match_rule(Rule.EOS)
            return exp.Intersect(this=left, expression=right)

        elif rule == Rule.EXCEPT_QUERY:
            left = self.build_query()
            right = self.build_query()
            self.stream.match_rule(Rule.EOS)
            return exp.Except(this=left, expression=right)

        elif rule == Rule.BEGIN_QUERY:
            self.stream.match_rule(Rule.EOS)
            return exp.Transaction()

        elif rule == Rule.COMMIT_QUERY:
            self.stream.match_rule(Rule.EOS)
            return exp.Commit()

        elif rule == Rule.ROLLBACK_QUERY:
            self.stream.match_rule(Rule.EOS)
            return exp.Rollback()

        return exp.Select()

    def build_expr(self) -> exp.Expression:
        if not self.stream.has_next():
            return exp.Star()

        act = self.stream.next()
        if act[0] == ActionType.PICK_SCHEMA:
            name = self.schema_list[act[1]] if act[1] < len(self.schema_list) else "col"
            if "." in name:
                t, c = name.split(".", 1)
                return exp.Column(this=exp.to_identifier(c), table=exp.to_identifier(t))
            return exp.Column(this=exp.to_identifier(name))

        elif act[0] == ActionType.PICK_VALUE:
            v = self.values[act[1]] if act[1] < len(self.values) else 0
            return exp.convert(v)

        rule = Rule(act[1])

        if rule == Rule.STAR:
            return exp.Star()

        elif rule == Rule.OP_IS_NULL:
            return exp.Is(this=self.build_expr(), expression=exp.Null())
        elif rule == Rule.OP_IS_NOT_NULL:
            return exp.Not(this=exp.Is(this=self.build_expr(), expression=exp.Null()))
        elif rule == Rule.OP_NOT:
            return exp.Not(this=self.build_expr())

        elif rule == Rule.OP_EQ:
            return exp.EQ(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_NEQ:
            return exp.NEQ(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_GT:
            return exp.GT(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_GTE:
            return exp.GTE(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_LT:
            return exp.LT(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_LTE:
            return exp.LTE(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_LIKE:
            return exp.Like(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_AND:
            lhs = self.build_expr()
            rhs = self.build_expr()
            if isinstance(lhs, exp.Or):
                lhs = exp.Paren(this=lhs)
            if isinstance(rhs, exp.Or):
                rhs = exp.Paren(this=rhs)
            return exp.And(this=lhs, expression=rhs)
        elif rule == Rule.OP_OR:
            return exp.Or(this=self.build_expr(), expression=self.build_expr())
        elif rule == Rule.OP_BETWEEN:
            this = self.build_expr()
            low = self.build_expr()
            high = self.build_expr()
            return exp.Between(this=this, low=low, high=high)
        elif rule in (Rule.OP_IN, Rule.OP_NOT_IN):
            this = self.build_expr()
            if self.stream.check_rule(Rule.SELECT_QUERY):
                sub = self.build_query()
                in_expr = exp.In(this=this, query=sub)
            else:
                items = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    items.append(self.build_expr())
                in_expr = exp.In(this=this, expressions=items)
            return exp.Not(this=in_expr) if rule == Rule.OP_NOT_IN else in_expr

        elif rule == Rule.FUNC_COUNT:
            return exp.Count(this=self.build_expr(), big_int=True)
        elif rule == Rule.FUNC_COUNT_STAR:
            return exp.Count(this=exp.Star(), big_int=True)
        elif rule == Rule.FUNC_COUNT_DISTINCT:
            return exp.Count(this=exp.Distinct(expressions=[self.build_expr()]), big_int=True)
        elif rule == Rule.FUNC_SUM:
            return exp.Sum(this=self.build_expr())
        elif rule == Rule.FUNC_AVG:
            return exp.Avg(this=self.build_expr())
        elif rule == Rule.FUNC_MIN:
            return exp.Min(this=self.build_expr())
        elif rule == Rule.FUNC_MAX:
            return exp.Max(this=self.build_expr())

        elif rule == Rule.WINDOW_SPEC:
            func = self.build_expr()
            parts = []
            if self.stream.match_rule(Rule.PARTITION_BY):
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    parts.append(self.build_expr())
            order_clause = None
            if self.stream.match_rule(Rule.CLAUSE_ORDER_BY):
                o_exprs = []
                while self.stream.has_next() and not self.stream.match_rule(Rule.END_LIST):
                    is_desc = False
                    if self.stream.match_rule(Rule.ORDER_DESC):
                        is_desc = True
                    else:
                        self.stream.match_rule(Rule.ORDER_ASC)
                    o_inner = self.build_expr()
                    o_exprs.append(exp.Ordered(this=o_inner, desc=is_desc))
                order_clause = exp.Order(expressions=o_exprs)
            return exp.Window(this=func, partition_by=parts if parts else None, order=order_clause)

        elif rule == Rule.FUNC_ROW_NUMBER:
            return exp.RowNumber()
        elif rule == Rule.FUNC_RANK:
            return exp.Rank()
        elif rule == Rule.FUNC_DENSE_RANK:
            return exp.DenseRank()
        elif rule == Rule.FUNC_LEAD:
            return exp.Lead(this=self.build_expr())
        elif rule == Rule.FUNC_LAG:
            return exp.Lag(this=self.build_expr())

        elif rule == Rule.CASE_EXPR:
            ifs = []
            while self.stream.match_rule(Rule.WHEN_CLAUSE):
                cond = self.build_expr()
                true_val = self.build_expr()
                ifs.append(exp.If(this=cond, true=true_val))
            self.stream.match_rule(Rule.END_LIST)
            default = self.build_expr() if self.stream.has_next() else None
            return exp.Case(ifs=ifs, default=default)

        return exp.Star()


def sql_to_actions(sql: str, schema_list: List[str], values: List[Any]) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Compiles a SQL string into a sequence of (action_type, target_id) and parent_rule_ids."""
    ast = sqlglot.parse_one(sql)
    compiler = ActionCompiler(schema_list, values)
    return compiler.compile(ast)


def actions_to_sql(
    actions: List[Tuple[int, int]],
    schema_list: List[str],
    values: List[Any],
    foreign_keys: Optional[Dict] = None,
    preferred_tables: Optional[Set[str]] = None,
    preferred_fk_cols: Optional[Set[str]] = None
) -> str:
    """Decompiles a sequence of (action_type, target_id) back into a valid SQL string."""
    decompiler = ActionDecompiler(
        actions,
        schema_list,
        values,
        foreign_keys,
        preferred_tables=preferred_tables,
        preferred_fk_cols=preferred_fk_cols
    )
    return decompiler.decompile()
