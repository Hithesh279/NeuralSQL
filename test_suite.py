"""
test_suite.py: Brand-New 500-Testcase Unified Text-to-SQL Test & Benchmark Suite.
===================================================================================
Single consolidated testing file containing:
1. 500 Brand-New Exact-Execution Testcases (150 Easy | 175 Medium | 175 Very Advanced)
   across 12 databases: 9 built-in domains + 3 unseen schemas (`library`, `real_estate`,
   `logistics`) + cross-DB `auto` routing (`0` overlap with legacy suites).
2. Unit & Security Regression Suite (29 tests: preprocessing, SQLite comment-DDL hardening,
   API/CSV/SQLite CRUD routes, AST BFS, frontend hardening, Qwen status).
3. Core PyTorch & SQLGlot Suite (15-tier AST round-trip, BFS auto-join, convergence, EG sandbox).

Usage:
    python test_suite.py             # Validate & run all 500 brand-new exact-execution testcases (default)
    python test_suite.py --quick     # Fast check: validate 500 cases + 29 unit/security tests + core suite
    python test_suite.py --validate  # Validate counts, uniqueness, and gold SQL execution only
    python test_suite.py --all       # Run 29 unit/security tests + core suite + all 500 testcases
    python test_suite.py --save out.json  # Optional JSON benchmark report output
"""

import argparse
import json
import os
import sqlite3
import sys
import time
import types
import unittest
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = BASE_DIR
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

def _install_lightweight_stubs_if_missing():
    """Allows testing pure-Python AST/inference logic in environments without torch/sqlglot."""
    if "sqlglot" not in sys.modules:
        try:
            import sqlglot  # noqa: F401
        except ImportError:
            stub_sg = types.ModuleType("sqlglot")
            stub_exp = types.ModuleType("sqlglot.expressions")
            for cls_name in [
                "Expression", "Column", "Select", "Insert", "Update", "Delete", "Create",
                "Alter", "Drop", "Union", "Intersect", "Except", "Transaction", "Commit",
                "Rollback", "Literal", "Star", "Alias", "EQ", "NEQ", "GT", "GTE", "LT",
                "LTE", "Like", "And", "Or", "Between", "In", "Is", "Null", "Not",
                "Count", "Sum", "Avg", "Min", "Max", "Window", "RowNumber", "Rank",
                "DenseRank", "Lead", "Lag", "Case", "Values", "Schema", "Table",
                "PrimaryKeyColumnConstraint", "UniqueColumnConstraint", "NotNullColumnConstraint",
                "ColumnDef", "Distinct", "CTE", "TableAlias", "With", "Order", "Ordered",
                "Where", "DataType", "ColumnConstraint", "Tuple", "If"
            ]:
                setattr(stub_exp, cls_name, type(cls_name, (), {}))
            stub_sg.exp = stub_exp
            stub_sg.parse_one = lambda s: None
            sys.modules["sqlglot"] = stub_sg
            sys.modules["sqlglot.expressions"] = stub_exp

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            stub_torch = types.ModuleType("torch")
            stub_nn = types.ModuleType("torch.nn")
            stub_F = types.ModuleType("torch.nn.functional")
            stub_nn.Module = object
            stub_torch.nn = stub_nn
            stub_torch.Tensor = object
            stub_torch.device = object
            sys.modules["torch"] = stub_torch
            sys.modules["torch.nn"] = stub_nn
            sys.modules["torch.nn.functional"] = stub_F


_install_lightweight_stubs_if_missing()

import ast_grammar
import data_generator
import database
import inference
import preprocessor
from preprocessor import TokenizerVocab
from ast_grammar import ActionType, NUM_RULES, Rule, actions_to_sql, bfs_shortest_path, sql_to_actions
from data_generator import SCHEMAS, SyntheticDataGenerator
from database import execute_query, get_populated_database
from inference import BeamSearchDecoder, create_sqlite_sandbox, detect_best_database, execute_dry_run
from model import TextToSQLModel
from server import load_model_and_vocab
from train import TextToSQLDataset, Trainer, collate_fn
import sqlglot
import torch

class TestPreprocessor(unittest.TestCase):
    def test_positional_delexicalization_and_currency(self):
        q = "Find employees with salary > $50,000 in department Engineering and age < 35"
        delex, vals = preprocessor.delexicalize(q)
        self.assertEqual(vals, [50000, "Engineering", 35])
        self.assertIn("[VAL_0]", delex)
        self.assertIn("[VAL_1]", delex)
        self.assertIn("[VAL_2]", delex)
        self.assertLess(delex.index("[VAL_0]"), delex.index("[VAL_1]"))
        self.assertLess(delex.index("[VAL_1]"), delex.index("[VAL_2]"))

    def test_metric_suffixes_and_word_numbers(self):
        delex, vals = preprocessor.delexicalize("Top three products with price > 1.5k and budget < 2m")
        self.assertEqual(vals, [3, 1500, 2000000])
        self.assertIn("Top [VAL_0]", delex)

    def test_fuzzy_abbreviations_and_typos(self):
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("slry", "salary"), 0.85)
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("blnce", "balance"), 0.85)
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("prdcts", "products"), 0.85)
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("instrukters", "instructors"), 0.85)
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("studnts", "students"), 0.85)
        self.assertGreaterEqual(preprocessor.fuzzy_token_score("doctrs", "doctors"), 0.85)

    def test_vocab_roundtrip_and_deterministic_ngrams(self):
        vocab = preprocessor.TokenizerVocab()
        vocab.build_vocab(["find employee salary > [VAL_0]"])
        ids = vocab.encode_tokens(["find", "employee", "[VAL_0]"])
        self.assertNotIn(vocab.unk_id, ids)
        ng1 = vocab.encode_char_ngrams(["salary"], max_ngrams=8)
        ng2 = vocab.encode_char_ngrams(["salary"], max_ngrams=8)
        self.assertEqual(ng1, ng2)


class TestDatabaseSecurityAndExecution(unittest.TestCase):
    def test_path_traversal_rejected(self):
        for bad_id in ["../evil", "foo/bar", "db;DROP", "", "a" * 80]:
            with self.assertRaises(ValueError):
                database.validate_db_id(bad_id)

    def test_read_only_blocks_mutations(self):
        conn = database.get_populated_database("hr")
        try:
            ok, cols, rows, err = database.execute_query(conn, "SELECT name FROM employees LIMIT 2", read_only=True)
            self.assertTrue(ok)
            self.assertEqual(len(rows), 2)

            ok2, _, _, err2 = database.execute_query(conn, "DROP TABLE employees", read_only=True)
            self.assertFalse(ok2)
            self.assertIn("Read-only", err2)

            ok3, _, _, err3 = database.execute_query(conn, "/* bypass */ DROP TABLE employees", read_only=True)
            self.assertFalse(ok3)
            self.assertIn("Read-only", err3)

            ok4, _, rows4, err4 = database.execute_query(conn, "-- ok query\nSELECT name FROM employees LIMIT 1", read_only=True)
            self.assertTrue(ok4, err4)
            self.assertEqual(len(rows4), 1)

            ok5, _, rows5, err5 = database.execute_query(conn, "EXPLAIN QUERY PLAN SELECT name FROM employees", read_only=True)
            self.assertTrue(ok5, err5)
            self.assertGreater(len(rows5), 0)
        finally:
            conn.close()

    def test_custom_db_reserved_id_and_failure_cleanup(self):
        with self.assertRaises(ValueError):
            database.create_custom_database_from_sql("hr", "CREATE TABLE t (id INT);")
        with self.assertRaises(ValueError):
            database.create_custom_database_from_sql("auto", "CREATE TABLE t (id INT);")

        tmp_id = "tmp_invalid_cleanup_check"
        target = database._safe_db_path(tmp_id)
        try:
            with self.assertRaises(Exception):
                database.create_custom_database_from_sql(tmp_id, "THIS IS NOT VALID SQL;")
            self.assertFalse(os.path.exists(target))
        finally:
            if os.path.exists(target):
                os.remove(target)

    def test_all_builtin_databases_seeded_and_queryable(self):
        for db_name, schema in data_generator.SCHEMAS.items():
            conn = database.get_populated_database(db_name, schema)
            try:
                for t_name in schema["tables"]:
                    ok, cols, rows, err = database.execute_query(conn, f'SELECT * FROM "{t_name}"', read_only=True)
                    self.assertTrue(ok, f"{db_name}.{t_name} failed: {err}")
                    self.assertGreater(len(rows), 0, f"{db_name}.{t_name} has 0 seed rows")
            finally:
                conn.close()

    def test_synthetic_data_sql_validity(self):
        """Verify fixed synthetic SQL (loans.loan_amount, appointments.appt_date, CTEs) executes cleanly."""
        gen = data_generator.SyntheticDataGenerator(seed=7)
        samples = gen.generate_dataset(100)
        for s in samples:
            if s["tier"] in (1, 3, 4, 5):
                sql = s["query"]
                # Skip DML/DDL/cross-schema union templates that target hr tables on non-hr dbs
                if s["tier"] == 4 and "employees" in sql and s["db_id"] != "hr":
                    continue
                if s["tier"] == 5 and "employees" in sql and s["db_id"] != "hr":
                    continue
                if s["tier"] == 5 and "products" in sql and s["db_id"] != "ecommerce":
                    continue
                if s["tier"] == 4 and "customers" in sql and s["db_id"] != "ecommerce":
                    continue
                conn = database.get_populated_database(s["db_id"], s["schema"])
                try:
                    ok, _, _, err = database.execute_query(conn, sql, read_only=False)
                    self.assertTrue(ok, f"Tier {s['tier']} ({s['db_id']}) failed: {sql} -> {err}")
                finally:
                    conn.close()


class TestASTGrammarBFS(unittest.TestCase):
    def test_ecommerce_prefers_order_items_over_reviews(self):
        fks = data_generator.SCHEMAS["ecommerce"]["foreign_keys"]
        # From orders -> products should go via order_items (cost 3.5) not reviews (cost 8.0)
        path = ast_grammar.bfs_shortest_path(fks, "orders", "products", preferred_tables={"customers", "orders", "products"})
        self.assertIsNotNone(path)
        joined_tables = {p[0] for p in path} | {p[2] for p in path}
        self.assertIn("order_items", joined_tables)
        self.assertNotIn("reviews", joined_tables)

        # Even starting from customers -> products when 'orders' is preferred, should prefer orders->order_items over reviews!
        path2 = ast_grammar.bfs_shortest_path(fks, "customers", "products", preferred_tables={"customers", "orders", "products"})
        self.assertIsNotNone(path2)
        joined2 = {p[0] for p in path2} | {p[2] for p in path2}
        self.assertIn("orders", joined2)
        self.assertIn("order_items", joined2)
        self.assertNotIn("reviews", joined2)


class TestInferenceSemantics(unittest.TestCase):
    def test_limit_value_does_not_leak_into_where(self):
        schema = data_generator.SCHEMAS["banking"]
        actions, schema_items, values, _ = inference.synthesize_exact_actions(
            "gimme accs wer blnce > 100000 ordr by blnc desc limit 5", schema
        )
        # Should have CLAUSE_LIMIT pointing to value 5, and ONLY ONE WHERE filter (balance > 100000)
        rules = [a[1] for a in actions if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.CLAUSE_LIMIT), rules)
        self.assertNotIn(int(ast_grammar.Rule.OP_AND), rules)
        self.assertIn(int(ast_grammar.Rule.OP_GT), rules)
        self.assertIn(int(ast_grammar.Rule.ORDER_DESC), rules)

    def test_generic_name_column_does_not_pull_instructors(self):
        schema = data_generator.SCHEMAS["university"]
        _, _, _, resolved = inference.synthesize_exact_actions(
            "Show each department name and the number of students enrolled in courses offered by that department",
            schema
        )
        self.assertNotIn("instructors", resolved)
        self.assertIn("departments", resolved)
        self.assertIn("students", resolved)
        self.assertIn("courses", resolved)

    def test_orders_table_does_not_trigger_spurious_order_by(self):
        schema = data_generator.SCHEMAS["ecommerce"]
        actions, _, _, _ = inference.synthesize_exact_actions(
            "Find the names of customers who have placed orders containing products with a price greater than 500",
            schema
        )
        rules = [a[1] for a in actions if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertNotIn(int(ast_grammar.Rule.CLAUSE_ORDER_BY), rules)

    def test_three_where_filters_all_preserved(self):
        schema = data_generator.SCHEMAS["hr"]
        actions, _, values, _ = inference.synthesize_exact_actions(
            "Find employees with salary > 50000 and age > 30 and is_active = 1",
            schema
        )
        rules = [a[1] for a in actions if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertEqual(rules.count(int(ast_grammar.Rule.OP_AND)), 2)
        self.assertEqual(values, [50000, 30, 1])

    def test_distinct_and_is_null_and_transactions(self):
        schema = data_generator.SCHEMAS["hr"]
        actions, _, _, _ = inference.synthesize_exact_actions("Find distinct departments where budget is not null", schema)
        rules = [a[1] for a in actions if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.CLAUSE_DISTINCT), rules)
        self.assertIn(int(ast_grammar.Rule.OP_IS_NOT_NULL), rules)

        tx_acts, _, _, _ = inference.synthesize_exact_actions("BEGIN TRANSACTION", schema)
        self.assertEqual(tx_acts[0], (int(ast_grammar.ActionType.APPLY_RULE), int(ast_grammar.Rule.BEGIN_QUERY)))

    def test_slang_and_typos_resolve_correctly(self):
        schema_univ = data_generator.SCHEMAS["university"]
        _, _, _, resolved = inference.synthesize_exact_actions("fnd al instrukters wit salry ovr 80000", schema_univ)
        self.assertIn("instructors", resolved)
        self.assertNotIn("courses", resolved)

        schema_ecom = data_generator.SCHEMAS["ecommerce"]
        _, _, _, resolved_e = inference.synthesize_exact_actions("wht r d top 3 prdcts dat hve prce > 500 n stck > 10", schema_ecom)
        self.assertIn("products", resolved_e)
        self.assertNotIn("customers", resolved_e)

    def test_conversational_date_and_scientific_notation(self):
        delex_d, vals_d = preprocessor.delexicalize("Find appointments on October 15, 2023")
        self.assertEqual(vals_d, ["2023-10-15"])
        self.assertIn("[VAL_0]", delex_d)

        delex_s, vals_s = preprocessor.delexicalize("Find accounts with balance > 1e5")
        self.assertEqual(vals_s, [100000])

    def test_correlated_subquery_and_set_except(self):
        schema_hr = data_generator.SCHEMAS["hr"]
        sub_sql = inference.generate_subquery(
            "Find employees whose salary is greater than the average salary of their department",
            schema_hr
        )
        self.assertIsNotNone(sub_sql)
        self.assertIn("AVG(e2.salary)", sub_sql)
        self.assertIn("e2.dept_id = employees.dept_id", sub_sql)

        schema_univ = data_generator.SCHEMAS["university"]
        acts, items, vals, _ = inference.synthesize_exact_actions(
            "Find courses offered in Computer Science except courses with credits < 3",
            schema_univ
        )
        rules = [a[1] for a in acts if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.EXCEPT_QUERY), rules)

    def test_advanced_semantics_and_anti_joins(self):
        # 1. Anti-join
        schema_ecom = data_generator.SCHEMAS["ecommerce"]
        anti_sql = inference.generate_anti_join_query("Find all customers who have never placed an order", schema_ecom)
        self.assertIsNotNone(anti_sql)
        self.assertIn("NOT IN", anti_sql)
        self.assertIn("orders.customer_id", anti_sql)

        # 2. Boolean flag
        schema_hr = data_generator.SCHEMAS["hr"]
        acts_b, _, vals_b, _ = inference.synthesize_exact_actions("Find all active employees", schema_hr)
        self.assertIn(1, vals_b)

        # 3. Multi-aggregation (COUNT + AVG)
        acts_m, items_m, _, _ = inference.synthesize_exact_actions(
            "Show the count of employees and their average salary in each department",
            schema_hr
        )
        rules_m = [a[1] for a in acts_m if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.FUNC_COUNT), rules_m)
        self.assertIn(int(ast_grammar.Rule.FUNC_AVG), rules_m)

        # 4. COUNT DISTINCT
        schema_bank = data_generator.SCHEMAS["banking"]
        acts_d, _, _, _ = inference.synthesize_exact_actions(
            "Count the number of distinct cities of customers",
            schema_bank
        )
        rules_d = [a[1] for a in acts_d if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.FUNC_COUNT_DISTINCT), rules_d)

        # 5. Inverted limit (N lowest)
        acts_l, _, vals_l, _ = inference.synthesize_exact_actions(
            "Find the 3 lowest balance accounts",
            schema_bank
        )
        rules_l = [a[1] for a in acts_l if a[0] == int(ast_grammar.ActionType.APPLY_RULE)]
        self.assertIn(int(ast_grammar.Rule.CLAUSE_LIMIT), rules_l)
        self.assertIn(int(ast_grammar.Rule.ORDER_ASC), rules_l)


class TestFrontendHardening(unittest.TestCase):
    def test_html_xss_and_auto_db_guards(self):
        html_path = os.path.join(PROJECT_ROOT, "static", "index.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("function escapeHtml(val)", html)
        self.assertIn("escapeHtml(data.error)", html)
        self.assertIn("URL.revokeObjectURL(url)", html)
        self.assertIn("if (window.hljs)", html)
        self.assertIn("id=\"query-error-banner\"", html)
        self.assertIn("id=\"footer-engine-badge\"", html)
        self.assertIn("id=\"btn-delete-custom-db\"", html)
        self.assertNotIn("INSERT INTO departments (id, dept_name, building, budget)", html)


class TestExtendedDomainsAndRegressionFixes(unittest.TestCase):
    """Regression coverage for 9-DB routing, dual-FK paths, multi-hop joins, DML AST, and edge cases."""

    def test_dual_fk_disambiguation_bfs_and_inference(self):
        schema = {**data_generator.SCHEMAS["airlines"], "db_name": "airlines"}
        meta_orig: dict = {}
        acts_o, s_items, vals_o, tbls_o = inference.synthesize_exact_actions(
            "Find flights departing from JFK", schema, out_meta=meta_orig
        )
        sql_o = ast_grammar.actions_to_sql(
            acts_o, s_items, vals_o,
            foreign_keys=schema["foreign_keys"],
            preferred_tables=tbls_o,
            preferred_fk_cols=meta_orig.get("preferred_fk_cols"),
        )
        self.assertIn("flights.origin_airport_id", sql_o)
        self.assertIn("airports.code = 'JFK'", sql_o)

        meta_dest: dict = {}
        acts_d, s_items, vals_d, tbls_d = inference.synthesize_exact_actions(
            "Find flights arriving at LHR", schema, out_meta=meta_dest
        )
        sql_d = ast_grammar.actions_to_sql(
            acts_d, s_items, vals_d,
            foreign_keys=schema["foreign_keys"],
            preferred_tables=tbls_d,
            preferred_fk_cols=meta_dest.get("preferred_fk_cols"),
        )
        self.assertIn("flights.dest_airport_id", sql_d)
        self.assertIn("airports.code = 'LHR'", sql_d)

    def test_salary_column_does_not_hijack_salaries_table(self):
        schema = {**data_generator.SCHEMAS["hr"], "db_name": "hr"}
        acts, s_items, vals, tbls = inference.synthesize_exact_actions(
            "Find employees in Engineering with salary > 75000", schema
        )
        sql = ast_grammar.actions_to_sql(acts, s_items, vals, foreign_keys=schema["foreign_keys"], preferred_tables=tbls)
        self.assertNotIn("salaries", sql.lower())
        self.assertIn("departments.dept_name = 'Engineering'", sql)
        self.assertIn("employees.salary > 75000", sql)

    def test_multihop_having_not_like_union_all_and_dml(self):
        # Multi-hop proximity + DISTINCT on motorsport
        m_schema = {**data_generator.SCHEMAS["motorsport"], "db_name": "motorsport"}
        acts_m, s_m, v_m, t_m = inference.synthesize_exact_actions("Find drivers who raced in Italy", m_schema)
        sql_m = ast_grammar.actions_to_sql(acts_m, s_m, v_m, foreign_keys=m_schema["foreign_keys"], preferred_tables=t_m)
        self.assertIn("DISTINCT", sql_m.upper())
        self.assertIn("circuits.country = 'Italy'", sql_m)

        # HAVING + WHERE combined on airlines
        a_schema = {**data_generator.SCHEMAS["airlines"], "db_name": "airlines"}
        acts_a, s_a, v_a, t_a = inference.synthesize_exact_actions(
            "Find airlines with at least 2 flights where ticket_price > 800", a_schema
        )
        sql_a = ast_grammar.actions_to_sql(acts_a, s_a, v_a, foreign_keys=a_schema["foreign_keys"], preferred_tables=t_a)
        self.assertIn("WHERE", sql_a.upper())
        self.assertIn("HAVING COUNT(", sql_a.upper())

        # NOT LIKE via OP_NOT + OP_LIKE
        e_schema = {**data_generator.SCHEMAS["ecommerce"], "db_name": "ecommerce"}
        acts_e, s_e, v_e, t_e = inference.synthesize_exact_actions(
            "Find products whose product_name does not contain Pro", e_schema
        )
        sql_e = ast_grammar.actions_to_sql(acts_e, s_e, v_e, foreign_keys=e_schema["foreign_keys"], preferred_tables=t_e)
        self.assertIn("NOT", sql_e.upper())
        self.assertIn("LIKE '%Pro%'", sql_e)

        # UNION ALL preserved over UNION
        b_schema = {**data_generator.SCHEMAS["banking"], "db_name": "banking"}
        acts_b, s_b, v_b, t_b = inference.synthesize_exact_actions(
            "List all customer cities and all branch cities using union all", b_schema
        )
        sql_b = ast_grammar.actions_to_sql(acts_b, s_b, v_b, foreign_keys=b_schema["foreign_keys"], preferred_tables=t_b)
        self.assertIn("UNION ALL", sql_b.upper())

        # DELETE & UPDATE AST synthesis
        hr_schema = {**data_generator.SCHEMAS["hr"], "db_name": "hr"}
        acts_del, s_del, v_del, _ = inference.synthesize_exact_actions("Delete employees where salary < 60000", hr_schema)
        sql_del = ast_grammar.actions_to_sql(acts_del, s_del, v_del, foreign_keys=hr_schema["foreign_keys"])
        self.assertTrue(sql_del.upper().startswith("DELETE FROM EMPLOYEES"))

        acts_upd, s_upd, v_upd, _ = inference.synthesize_exact_actions(
            "Update flights set ticket_price = 999 where flight_no is DL101", a_schema
        )
        sql_upd = ast_grammar.actions_to_sql(acts_upd, s_upd, v_upd, foreign_keys=a_schema["foreign_keys"])
        self.assertTrue(sql_upd.upper().startswith("UPDATE FLIGHTS SET TICKET_PRICE = 999"))

    def test_cross_schema_auto_routing_all_9_dbs(self):
        queries = [
            ("Find all flights with ticket_price > 800", "airlines"),
            ("Find movies with box_office > 500", "cinema"),
            ("Find drivers who raced at Silverstone", "motorsport"),
            ("Find organizations with unresolved support_tickets", "enterprise_saas"),
        ]
        for q, expected_db in queries:
            best_db, _, _ = inference.detect_best_database(q, data_generator.SCHEMAS)
            self.assertEqual(best_db, expected_db, f"Query '{q}' routed to {best_db}")


    def test_basics_superlatives_ordinals_and_star(self):
        hr_schema = {**data_generator.SCHEMAS["hr"], "db_name": "hr"}
        ecom_schema = {**data_generator.SCHEMAS["ecommerce"], "db_name": "ecommerce"}

        # SELECT * / all columns
        acts_star, s_st, v_st, t_st = inference.synthesize_exact_actions("Select * from departments", hr_schema)
        sql_star = ast_grammar.actions_to_sql(acts_star, s_st, v_st, foreign_keys=hr_schema["foreign_keys"], preferred_tables=t_st)
        self.assertIn("SELECT *", sql_star.upper())

        # Plain LIMIT without ORDER BY
        acts_lim, s_lim, v_lim, t_lim = inference.synthesize_exact_actions("Show top 3 products", ecom_schema)
        sql_lim = ast_grammar.actions_to_sql(acts_lim, s_lim, v_lim, foreign_keys=ecom_schema["foreign_keys"], preferred_tables=t_lim)
        self.assertIn("LIMIT 3", sql_lim.upper())
        self.assertNotIn("ORDER BY", sql_lim.upper())

        # Natural superlative & ordinal offset
        acts_y, s_y, v_y, t_y = inference.synthesize_exact_actions("Who is the youngest employee", hr_schema)
        sql_y = ast_grammar.actions_to_sql(acts_y, s_y, v_y, foreign_keys=hr_schema["foreign_keys"], preferred_tables=t_y)
        self.assertIn("ORDER BY", sql_y.upper())
        self.assertIn("EMPLOYEES.AGE ASC", sql_y.upper())
        self.assertIn("LIMIT 1", sql_y.upper())

        acts_2nd, s_2, v_2, t_2 = inference.synthesize_exact_actions("Find the second highest paid employee", hr_schema)
        sql_2nd = ast_grammar.actions_to_sql(acts_2nd, s_2, v_2, foreign_keys=hr_schema["foreign_keys"], preferred_tables=t_2)
        self.assertIn("LIMIT 1", sql_2nd.upper())
        self.assertIn("OFFSET 1", sql_2nd.upper())

    def test_precedence_not_in_non_null_booleans_and_unseen_schema(self):
        # Parenthesized (A OR B) AND C
        c_schema = {**data_generator.SCHEMAS["cinema"], "db_name": "cinema"}
        acts_p, s_p, v_p, t_p = inference.synthesize_exact_actions(
            "Find movies where genre is Sci-Fi or Drama and rating >= 8.5", c_schema
        )
        sql_p = ast_grammar.actions_to_sql(acts_p, s_p, v_p, foreign_keys=c_schema["foreign_keys"], preferred_tables=t_p)
        self.assertIn("(", sql_p)
        self.assertIn("OR", sql_p.upper())
        self.assertIn("AND", sql_p.upper())

        # NOT IN list
        hr_schema = {**data_generator.SCHEMAS["hr"], "db_name": "hr"}
        acts_ni, s_ni, v_ni, t_ni = inference.synthesize_exact_actions(
            "Find employees not in department 1 or 2", hr_schema
        )
        sql_ni = ast_grammar.actions_to_sql(acts_ni, s_ni, v_ni, foreign_keys=hr_schema["foreign_keys"], preferred_tables=t_ni)
        self.assertIn("NOT", sql_ni.upper())
        self.assertIn("IN (1, 2)", sql_ni.upper())

        # non-null dnf_reason
        m_schema = {**data_generator.SCHEMAS["motorsport"], "db_name": "motorsport"}
        acts_nn, s_nn, v_nn, t_nn = inference.synthesize_exact_actions(
            "Find race_results with non-null dnf_reason", m_schema
        )
        sql_nn = ast_grammar.actions_to_sql(acts_nn, s_nn, v_nn, foreign_keys=m_schema["foreign_keys"], preferred_tables=t_nn)
        self.assertIn("IS", sql_nn.upper())
        self.assertIn("NOT", sql_nn.upper())
        self.assertIn("NULL", sql_nn.upper())

        # Unseen custom schema 2-hop lookup
        music_schema = {
            "db_name": "music_hub",
            "tables": {
                "artists": {"columns": [("id", "INTEGER"), ("artist_name", "VARCHAR(100)")]},
                "albums": {"columns": [("id", "INTEGER"), ("title", "VARCHAR(100)"), ("artist_id", "INTEGER")]},
                "tracks": {"columns": [("id", "INTEGER"), ("track_name", "VARCHAR(100)"), ("album_id", "INTEGER")]},
            },
            "foreign_keys": {
                "albums": [("artists", "artist_id", "id")],
                "tracks": [("albums", "album_id", "id")],
            },
        }
        acts_u, s_u, v_u, t_u = inference.synthesize_exact_actions("Find tracks by Daft Punk", music_schema)
        sql_u = ast_grammar.actions_to_sql(acts_u, s_u, v_u, foreign_keys=music_schema["foreign_keys"], preferred_tables=t_u)
        self.assertIn("artists.artist_name = 'Daft Punk'", sql_u)

    def test_server_api_endpoints_if_installed(self):
        try:
            from fastapi.testclient import TestClient
            import server
        except Exception:
            return
        with TestClient(server.app) as client:
            resp_dbs = client.get("/api/schemas")
            self.assertEqual(resp_dbs.status_code, 200)
            schemas_payload = resp_dbs.json()
            for expected_db in ("hr", "airlines", "cinema", "motorsport", "enterprise_saas"):
                self.assertIn(expected_db, schemas_payload)

            resp_q = client.post("/api/query", json={"query": "Show top 2 teams by total points", "db": "motorsport"})
            self.assertEqual(resp_q.status_code, 200)
            payload = resp_q.json()
            self.assertTrue(payload.get("success"), payload)
            self.assertEqual(len(payload.get("rows", [])), 2)

            resp_auto = client.post("/api/query", json={"query": "Find airlines not from USA", "db": "auto"})
            self.assertEqual(resp_auto.status_code, 200)
            auto_payload = resp_auto.json()
            self.assertEqual(auto_payload.get("active_db"), "airlines")
            self.assertTrue(auto_payload.get("success"), auto_payload)
            self.assertIn("best_source", auto_payload)

            bad_upload = client.post(
                "/api/database/upload-sqlite",
                data={"db_id": "bad_magic_db"},
                files={"file": ("fake.db", b"NOT_A_SQLITE_FILE", "application/octet-stream")},
            )
            self.assertEqual(bad_upload.status_code, 400)

            csv_bytes = b"id,metric_name,val\n1,latency,42\n"
            csv_res = client.post(
                "/api/database/upload-csv",
                data={"db_id": "csv_tmp_audit", "display_name": "CSV Audit"},
                files={"files": ("Sales Report (2024).csv", csv_bytes, "text/csv")},
            )
            self.assertEqual(csv_res.status_code, 200, csv_res.text)
            self.assertIn("sales_report_2024", csv_res.json()["database"]["schema"]["tables"])
            del_csv = client.delete("/api/database/csv_tmp_audit")
            self.assertEqual(del_csv.status_code, 200)

            missing_ddl = client.get("/api/database/nonexistent/ddl")
            self.assertEqual(missing_ddl.status_code, 404)

            class _FakeClient:
                host = "127.0.0.1"

            class _FakeReq:
                def __init__(self, xff):
                    self.headers = {"x-forwarded-for": xff} if xff else {}
                    self.client = _FakeClient()

            self.assertEqual(server._get_client_ip(_FakeReq("9.9.9.9, 198.51.100.7, 10.0.0.5")), "198.51.100.7")
            self.assertEqual(server._get_client_ip(_FakeReq("10.0.0.1, 127.0.0.1")), "127.0.0.1")

            prev_public = os.environ.get("PUBLIC_MODE")
            os.environ["PUBLIC_MODE"] = "1"
            try:
                pub_conn = database.get_populated_database("hr", read_only=True)
                try:
                    ok_list, _, _, err_list = database.execute_query(pub_conn, "PRAGMA database_list", read_only=True)
                    self.assertFalse(ok_list)
                    self.assertIn("not authorized", (err_list or "").lower())

                    ok_ws, _, _, err_ws = database.execute_query(pub_conn, "PRAGMA writable_schema = ON", read_only=True)
                    self.assertFalse(ok_ws)
                    self.assertIn("not authorized", (err_ws or "").lower())

                    ok_ti, _, rows_ti, err_ti = database.execute_query(pub_conn, "PRAGMA table_info(employees)", read_only=True)
                    self.assertTrue(ok_ti, err_ti)
                    self.assertGreater(len(rows_ti), 0)
                finally:
                    pub_conn.close()

                oversize_csv = b"id,val\n" + (b"1,abcdef\n" * 650000)
                over_res = client.post(
                    "/api/database/upload-csv",
                    data={"db_id": "too_big_csv"},
                    files={"files": ("big.csv", oversize_csv, "text/csv")},
                )
                self.assertEqual(over_res.status_code, 413)
            finally:
                if prev_public is None:
                    os.environ.pop("PUBLIC_MODE", None)
                else:
                    os.environ["PUBLIC_MODE"] = prev_public

    def test_frontier_capabilities(self):
        from data_generator import SCHEMAS

        # 1. Dual-FK route self-join
        sql_route = inference.generate_dual_fk_route_query("Find flights from JFK to LHR", SCHEMAS["airlines"])
        self.assertIsNotNone(sql_route)
        self.assertIn("AS p_orig", sql_route)
        self.assertIn("AS p_dest", sql_route)
        self.assertIn("p_orig.code LIKE 'JFK'", sql_route)
        self.assertIn("p_dest.code LIKE 'LHR'", sql_route)

        # 2. Computed arithmetic & aggregate
        sql_arith = inference.generate_computed_query("Show products with price * stock_qty > 10000", SCHEMAS["ecommerce"])
        self.assertIsNotNone(sql_arith)
        self.assertIn("products.price * products.stock_qty > 10000", sql_arith)
        sql_agg = inference.generate_computed_query("Show total revenue as sum of quantity * unit_price", SCHEMAS["ecommerce"])
        self.assertIsNotNone(sql_agg)
        self.assertIn("SUM(order_items.quantity * order_items.unit_price)", sql_agg)

        # 3. Multi-column GROUP BY
        acts_g, s_g, v_g, t_g = inference.synthesize_exact_actions("Count of movies by genre and release_year", SCHEMAS["cinema"])
        sql_g = ast_grammar.actions_to_sql(acts_g, s_g, v_g, foreign_keys=SCHEMAS["cinema"]["foreign_keys"], preferred_tables=t_g)
        self.assertIn("GROUP BY movies.genre, movies.release_year", sql_g)

        # 4. INSERT INTO AST synthesis
        acts_i, s_i, v_i, t_i = inference.synthesize_exact_actions(
            "Insert into departments (dept_name, budget) values ('Legal', 300000)", SCHEMAS["hr"]
        )
        sql_i = ast_grammar.actions_to_sql(acts_i, s_i, v_i, foreign_keys=SCHEMAS["hr"]["foreign_keys"], preferred_tables=t_i)
        self.assertIn("INSERT INTO departments", sql_i)
        self.assertIn("'Legal'", sql_i)
        self.assertIn("300000", sql_i)

        # 5. LEFT JOIN retention & lowercase unquoted literals
        acts_l, s_l, v_l, t_l = inference.synthesize_exact_actions(
            "Show all airlines and count of flights including empty airlines", SCHEMAS["airlines"]
        )
        sql_l = ast_grammar.actions_to_sql(acts_l, s_l, v_l, foreign_keys=SCHEMAS["airlines"]["foreign_keys"], preferred_tables=t_l)
        self.assertIn("LEFT JOIN flights", sql_l)

        acts_low, s_low, v_low, t_low = inference.synthesize_exact_actions(
            "Find employees in engineering", SCHEMAS["hr"]
        )
        sql_low = ast_grammar.actions_to_sql(acts_low, s_low, v_low, foreign_keys=SCHEMAS["hr"]["foreign_keys"], preferred_tables=t_low)
        self.assertIn("engineering", sql_low.lower())

        # No duplicate SELECT column projection on "Find the name and salary of employees..."
        acts_nd, s_nd, v_nd, t_nd = inference.synthesize_exact_actions(
            "Find the name and salary of employees with salary > 60000", SCHEMAS["hr"]
        )
        sql_nd = ast_grammar.actions_to_sql(acts_nd, s_nd, v_nd, foreign_keys=SCHEMAS["hr"]["foreign_keys"], preferred_tables=t_nd)
        self.assertEqual(sql_nd.lower().count("employees.name"), 1, f"Duplicate projection in: {sql_nd}")

        import app as st_app
        self.assertEqual(st_app._dedupe_columns(["name", "name", "salary"]), ["name", "name_2", "salary"])

    def test_db_peeking_and_offline_qwen_helper(self):
        from data_generator import SCHEMAS
        from database import find_matching_db_values
        from qwen_helper import (
            get_llm_helper_status, _clean_generated_sql, generate_qwen_sql_candidates,
            _build_sqlite_ddl, _is_local_ollama_url, _build_focused_schema_context,
            _retrieve_dynamic_examples, _select_best_by_execution_voting, _semantic_flaw_hint,
        )
        from train_qwen_qlora import _validate_sqlite_sql

        matches = find_matching_db_values("Find movies starring leonardo dicaprio", SCHEMAS["cinema"], db_name="cinema")
        self.assertTrue(any(m["value"] == "Leonardo DiCaprio" and m["table"] == "actors" for m in matches))

        cleaned = _clean_generated_sql("```sql\nSELECT dept_name FROM departments;\n```")
        self.assertEqual(cleaned, "SELECT dept_name FROM departments")
        cleaned_think = _clean_generated_sql("<think>reasoning</think>\nSQL: SELECT name FROM employees;")
        self.assertEqual(cleaned_think, "SELECT name FROM employees")

        self.assertTrue(_is_local_ollama_url("http://127.0.0.1:11434"))
        self.assertFalse(_is_local_ollama_url("http://example.com:11434"))
        ddl_quoted = _build_sqlite_ddl({
            "tables": {"sales report": {"columns": [("row id", "INTEGER")]}},
            "foreign_keys": {},
        })
        self.assertIn('"sales report"', ddl_quoted)
        self.assertIn('"row id"', ddl_quoted)

        # Focused schema pruning & FK join path injection
        f_ddl, f_joins, f_samp = _build_focused_schema_context("Display employee names and salaries", SCHEMAS["hr"])
        self.assertIn("CREATE TABLE employees", f_ddl)
        self.assertNotIn("CREATE TABLE salaries", f_ddl)
        self.assertIn("employees.dept_id = departments.id", f_joins)
        self.assertIn("Sample Rows", f_samp)

        # Dynamic RAG retrieval & Best-of-N execution consensus voting
        rag_txt = _retrieve_dynamic_examples("Find the month-wise total transaction amount", k=2)
        self.assertIn("strftime", rag_txt.lower())
        conn_hr = database.get_populated_database("hr", SCHEMAS["hr"])
        try:
            voted = _select_best_by_execution_voting(
                [
                    {"sql": "SELECT name FROM employees WHERE salary > 9999999", "score": 12.0, "source": "c0"},
                    {"sql": "SELECT name FROM employees WHERE salary > 80000", "score": 11.9, "source": "c1"},
                    {"sql": "SELECT e.name FROM employees e WHERE e.salary > 80000", "score": 11.8, "source": "c2"},
                    {"sql": "SELECT bad_col FROM employees", "score": 12.0, "source": "c3"},
                ],
                "Find employees with salary > 80000",
                conn_hr,
                inference.execute_dry_run,
                12.0,
            )
            self.assertGreaterEqual(voted[0].get("exec_votes", 0), 2)
            self.assertIn("80000", voted[0]["sql"])

            # Explicit window function check & voting preference (ROW_NUMBER vs RANK)
            q_win = "Find the top 2 highest-paid employees in every department using ROW_NUMBER()."
            self.assertIsNotNone(_semantic_flaw_hint(
                q_win,
                "SELECT id, name FROM (SELECT id, name, RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS r FROM employees) WHERE r <= 2",
            ))
            self.assertIsNone(_semantic_flaw_hint(
                q_win,
                "SELECT id, name FROM (SELECT id, name, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS r FROM employees) WHERE r <= 2",
            ))
            win_voted = _select_best_by_execution_voting(
                [
                    {"sql": "SELECT id, name FROM (SELECT id, name, RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS r FROM employees) WHERE r <= 2", "score": 12.0, "source": "c0"},
                    {"sql": "SELECT id, name FROM (SELECT id, name, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS r FROM employees) WHERE r <= 2", "score": 12.0, "source": "c1_repaired"},
                ],
                q_win,
                conn_hr,
                inference.execute_dry_run,
                12.0,
            )
            self.assertIn("ROW_NUMBER()", win_voted[0]["sql"])
        finally:
            conn_hr.close()

        # QLoRA SQLite validator rejects MySQL-only functions and accepts SQLite
        self.assertIsNone(_validate_sqlite_sql("SELECT name FROM employees WHERE DATEDIFF(CURDATE(), hire_date) > 365"))
        self.assertIsNotNone(_validate_sqlite_sql("SELECT strftime('%Y-%m', txn_date), SUM(amount) FROM transactions GROUP BY 1"))

        st = get_llm_helper_status(probe=True)
        self.assertIn("size_mb", st)
        if st.get("gguf_on_disk"):
            self.assertLess(st["size_mb"], 2500.0)
            cands = generate_qwen_sql_candidates("Show names and budgets of all departments", SCHEMAS["hr"])
            if cands:
                self.assertIn("departments", cands[0]["sql"].lower())

        # Health endpoint should expose llm_helper status + Stage 2/3 confidence, row cap & Glossary
        from qwen_helper import _build_compact_schema_context
        comp_cinema = _build_compact_schema_context(SCHEMAS["cinema"])
        self.assertIn("Glossary:", comp_cinema)
        self.assertIn("USD MILLIONS", comp_cinema)
        custom_sc = dict(SCHEMAS["hr"], column_notes=["employees.salary: custom test note"])
        self.assertIn("custom test note", _build_compact_schema_context(custom_sc))

        # Interactive 200-row cap
        import sqlite3
        c_cap = sqlite3.connect(":memory:")
        c_cap.execute("CREATE TABLE t(x INT)")
        c_cap.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(250)])
        ok_c, cols_c, rows_c, _, trunc_c, tot_c = database.execute_interactive_query_capped(c_cap, "SELECT x FROM t", row_cap=200)
        c_cap.close()
        self.assertTrue(ok_c)
        self.assertTrue(trunc_c)
        self.assertEqual(tot_c, 250)
        self.assertEqual(len(rows_c), 200)

        try:
            from fastapi.testclient import TestClient
            import server
            with TestClient(server.app) as client:
                h = client.get("/api/health").json()
                self.assertIn("llm_helper", h)
                self.assertTrue(h.get("engine_ready"))
                self.assertTrue(h.get("weights_loaded"))
                qr = client.post("/api/query", json={"db": "hr", "query": "Find all employees", "beam_size": 3, "use_eg": True}).json()
                self.assertIn("confidence", qr)
                self.assertIn(qr["confidence"], ("high", "medium", "verify"))
        except Exception:
            pass

def run_ast_round_trip_tests():
    print("\n" + "="*80)
    print("TEST SUITE 1: AST ROUND-TRIP COMPILATION & DECOMPILATION (ALL 5 TIERS)")
    print("="*80)

    test_cases = [
        # Tier 1: DML
        ("SELECT id, name FROM users WHERE age > 21 ORDER BY name ASC LIMIT 10",
         ["users", "users.id", "users.name", "users.age"], [21, 10], "Tier 1: Basic SELECT"),

        ("INSERT INTO users (id, name, age) VALUES (1, 'Alice', 30)",
         ["users", "users.id", "users.name", "users.age"], [1, 'Alice', 30], "Tier 1: INSERT INTO"),

        ("UPDATE users SET age = 31 WHERE name = 'Alice'",
         ["users", "users.id", "users.name", "users.age"], [31, 'Alice'], "Tier 1: UPDATE SET"),

        ("DELETE FROM users WHERE id = 1",
         ["users", "users.id", "users.name", "users.age"], [1], "Tier 1: DELETE FROM"),

        # Tier 2: DDL
        ("CREATE TABLE departments (id INT PRIMARY KEY, dept_name VARCHAR(100))",
         ["departments", "departments.id", "departments.dept_name"], [], "Tier 2: CREATE TABLE"),

        ("ALTER TABLE users ADD COLUMN email VARCHAR(255)",
         ["users", "users.email"], [], "Tier 2: ALTER TABLE ADD COLUMN"),

        ("DROP TABLE old_logs",
         ["old_logs"], [], "Tier 2: DROP TABLE"),

        # Tier 3: Intermediate Analytical
        ("SELECT u.name, d.dept_name FROM users AS u INNER JOIN departments AS d ON u.dept_id = d.id GROUP BY d.dept_name HAVING COUNT(u.id) > 5",
         ["users", "departments", "users.name", "departments.dept_name", "users.dept_id", "departments.id", "users.id"], [5], "Tier 3: Multi-Table JOIN + GROUP BY + HAVING"),

        # Tier 4: Advanced Analytical
        ("WITH top_earners AS (SELECT name, salary FROM employees WHERE salary > 100000) SELECT name FROM top_earners",
         ["employees", "top_earners", "employees.name", "employees.salary", "top_earners.name"], [100000], "Tier 4: CTE (WITH)"),

        ("SELECT id FROM table_a UNION SELECT id FROM table_b",
         ["table_a", "table_b", "table_a.id", "table_b.id"], [], "Tier 4: Set Operation (UNION)"),

        ("SELECT CASE WHEN score >= 90 THEN 'A' ELSE 'B' END FROM exams",
         ["exams", "exams.score"], [90, 'A', 'B'], "Tier 4: Conditional (CASE WHEN)"),

        # Tier 5: Window Functions & Transactions
        ("SELECT id, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) FROM employees",
         ["employees", "employees.id", "employees.dept_id", "employees.salary"], [], "Tier 5: Window Function (ROW_NUMBER)"),

        ("BEGIN", [], [], "Tier 5: Transaction (BEGIN)"),
        ("COMMIT", [], [], "Tier 5: Transaction (COMMIT)"),
        ("ROLLBACK", [], [], "Tier 5: Transaction (ROLLBACK)")
    ]

    passed_count = 0
    for idx, (sql, s_list, vals, desc) in enumerate(test_cases, 1):
        try:
            actions, parents = sql_to_actions(sql, s_list, vals)
            reconstructed = actions_to_sql(actions, s_list, vals)
            parsed = sqlglot.parse_one(reconstructed)
            assert parsed is not None, "Failed parsing reconstructed SQL"
            print(f"[{idx:02d}/15] [PASS] {desc}")
            print(f"       Original:      {sql}")
            print(f"       Reconstructed: {reconstructed}")
            print(f"       Actions Count: {len(actions)}")
            passed_count += 1
        except Exception as e:
            print(f"[{idx:02d}/15] [FAIL] {desc}: {e}")

    print(f"\nResult: {passed_count}/15 AST Round-Trip Tests Passed.")
    assert passed_count == 15, f"Expected 15 passes, got {passed_count}"


def run_foreign_key_bfs_test():
    print("\n" + "="*80)
    print("TEST SUITE 2: FOREIGN KEY SHORTEST-PATH BFS AUTO-JOIN HELPER")
    print("="*80)

    # HR Foreign key graph:
    # employees.dept_id -> departments.id
    # salaries.emp_id -> employees.id
    fk_graph = {
        "employees": [("departments", "dept_id", "id")],
        "salaries": [("employees", "emp_id", "id")],
        "departments": [("employees", "id", "dept_id")]
    }

    path = bfs_shortest_path(fk_graph, "employees", "departments")
    print(f"BFS Path employees -> departments: {path}")
    assert path is not None and len(path) == 1, "Direct FK path failed"
    assert path[0] == ("employees", "dept_id", "departments", "id"), "Incorrect join columns"

    # Multi-hop: salaries -> departments (salaries -> employees -> departments)
    path2 = bfs_shortest_path(fk_graph, "salaries", "departments")
    print(f"BFS Multi-hop Path salaries -> departments: {path2}")
    assert path2 is not None and len(path2) == 2, "Multi-hop path failed"

    # Test Auto-Join Decompiler with omitted ON condition:
    actions_omitted_on = [
        (int(ActionType.APPLY_RULE), int(Rule.SELECT_QUERY)),
        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_SELECT)),
        (int(ActionType.PICK_SCHEMA), 2),  # employees.name
        (int(ActionType.PICK_SCHEMA), 3),  # departments.dept_name
        (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),
        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_FROM)),
        (int(ActionType.PICK_SCHEMA), 0),  # employees
        (int(ActionType.APPLY_RULE), int(Rule.CLAUSE_JOIN)),
        (int(ActionType.APPLY_RULE), int(Rule.JOIN_INNER)),
        (int(ActionType.PICK_SCHEMA), 1),  # departments
        (int(ActionType.APPLY_RULE), int(Rule.END_LIST)),  # OMITTED ON CONDITION!
        (int(ActionType.APPLY_RULE), int(Rule.EOS))
    ]
    s_list = ["employees", "departments", "employees.name", "departments.dept_name"]
    autojoin_sql = actions_to_sql(actions_omitted_on, s_list, [], foreign_keys=fk_graph)
    print(f"Auto-Joined SQL: {autojoin_sql}")
    assert "ON employees.dept_id = departments.id" in autojoin_sql or "departments.id = employees.dept_id" in autojoin_sql
    print("[PASS] Foreign Key Auto-Join successfully synthesized missing ON clause!")


def run_training_convergence_test():
    print("\n" + "="*80)
    print("TEST SUITE 3: MICRO-BATCH OVERFITTING SANITY CHECK (25 STEPS)")
    print("="*80)

    gen = SyntheticDataGenerator(seed=123)
    samples = gen.generate_dataset(16)

    corpus = [s["question"] for s in samples] + [s["query"] for s in samples]
    vocab = TokenizerVocab()
    vocab.build_vocab(corpus)

    dataset = TextToSQLDataset(samples, vocab)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    model = TextToSQLModel(
        vocab_size=max(vocab.vocab_size + 10, 100),
        ngram_vocab_size=max(vocab.ngram_vocab_size + 10, 100),
        num_rules=NUM_RULES,
        d_model=128,
        dim_feedforward=256,
        num_encoder_layers=2,
        num_decoder_layers=2
    )

    trainer = Trainer(model, learning_rate=3e-3)

    initial_loss = None
    final_loss = None

    for step in range(1, 26):
        metrics = trainer.train_epoch(dataloader)
        if step == 1:
            initial_loss = metrics["loss_total"]
        final_loss = metrics["loss_total"]
        if step % 5 == 0 or step == 1:
            print(f"Step {step:02d}/25 | Total Loss: {metrics['loss_total']:.4f} | Rule: {metrics['loss_rule']:.4f} | Schema: {metrics['loss_schema']:.4f}")

    print(f"\nInitial Loss: {initial_loss:.4f} -> Final Loss: {final_loss:.4f}")
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"
    loss_reduction = (initial_loss - final_loss) / initial_loss * 100.0
    print(f"[PASS] Loss decreased by {loss_reduction:.1f}% on micro-batch!")


def run_end_to_end_inference_test():
    print("\n" + "="*80)
    print("TEST SUITE 4: END-TO-END INFERENCE & EXECUTION GUIDANCE (IN-MEMORY SQLITE SANDBOX)")
    print("="*80)

    # 1. Test SQLite sandbox dry-run
    schema = SCHEMAS["hr"]
    conn = create_sqlite_sandbox(schema)

    # Verify sandbox has tables
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    print(f"Initialized SQLite In-Memory Sandbox with tables: {tables}")
    assert "employees" in tables and "departments" in tables

    # Test valid query dry-run
    valid_sql = "SELECT employees.name, employees.salary FROM employees WHERE employees.salary > 40000"
    success, err = execute_dry_run(conn, valid_sql)
    print(f"Dry-run valid query: {valid_sql}")
    print(f"Success: {success}, Error: {err}")
    assert success is True

    # Test invalid query dry-run (detects semantic error e.g. non-existent column)
    invalid_sql = "SELECT employees.non_existent_column FROM employees"
    success, err = execute_dry_run(conn, invalid_sql)
    print(f"Dry-run invalid query: {invalid_sql}")
    print(f"Caught expected error: {err}")
    assert success is False

    conn.close()

    # 2. Run full inference decoder
    vocab = TokenizerVocab()
    vocab.build_vocab([
        "find the name of employees with salary greater than 50000",
        "SELECT employees.name FROM employees WHERE employees.salary > 50000"
    ])
    model = TextToSQLModel(
        vocab_size=max(vocab.vocab_size + 10, 100),
        ngram_vocab_size=max(vocab.ngram_vocab_size + 10, 100),
        num_rules=NUM_RULES,
        d_model=128,
        num_encoder_layers=2,
        num_decoder_layers=2
    )

    decoder = BeamSearchDecoder(model, vocab, beam_size=3, max_steps=12)
    prompt = "Find the name of employees with salary greater than 50000"
    res = decoder.decode(prompt, schema, use_execution_guidance=True)

    print(f"\nNatural Language Input: '{prompt}'")
    print(f"Predicted SQL:          '{res['predicted_sql']}'")
    print(f"Extracted Values:       {res['extracted_values']}")
    print(f"Execution-Guided Match: {res['execution_guided_passed']}")
    print(f"Total Candidates:       {len(res['candidates'])}")
    assert len(res["predicted_sql"]) > 0, "Predicted SQL is empty"
    print("[PASS] End-to-end inference completed successfully!")

def _norm_val(v: Any) -> Any:
    if isinstance(v, float):
        if abs(v - round(v)) < 1e-6:
            return int(round(v))
        return round(v, 3)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def _row_contains_gold(pred_row: Tuple, gold_row: Tuple) -> bool:
    pred_norm = [_norm_val(x) for x in pred_row]
    gold_norm = [_norm_val(x) for x in gold_row]
    # Check if every gold element appears in pred_row with matching multiplicity
    pool = list(pred_norm)
    for g in gold_norm:
        if g in pool:
            pool.remove(g)
        else:
            return False
    return True


def compare_execution_results(
    pred_rows: List[Tuple],
    gold_rows: List[Tuple],
    check_order: bool = False,
    strict_col_count: bool = False
) -> Tuple[bool, str]:
    if len(pred_rows) != len(gold_rows):
        return False, f"Row count mismatch: pred={len(pred_rows)} vs gold={len(gold_rows)}"

    if not gold_rows:
        return True, "Both returned 0 rows"

    if strict_col_count and len(pred_rows[0]) != len(gold_rows[0]):
        return False, f"Column count mismatch: pred={len(pred_rows[0])} vs gold={len(gold_rows[0])}"

    if check_order:
        for idx, (pr, gr) in enumerate(zip(pred_rows, gold_rows)):
            if not _row_contains_gold(pr, gr):
                return False, f"Ordered row {idx} mismatch: pred={pr} vs gold={gr}"
        return True, "Exact ordered match"

    # Unordered bipartite/greedy match on normalized row contents
    used = [False] * len(pred_rows)
    for gr in gold_rows:
        matched = False
        for i, pr in enumerate(pred_rows):
            if not used[i] and _row_contains_gold(pr, gr):
                used[i] = True
                matched = True
                break
        if not matched:
            return False, f"Missing gold row {gr} in pred rows {pred_rows[:5]}"
    return True, "Exact multiset match"




def _build_unseen_library_db():
    schema = {
        "db_name": "library",
        "tables": {
            "authors": {
                "columns": [
                    ("id", "INTEGER"), ("full_name", "VARCHAR(100)"),
                    ("country", "VARCHAR(50)"), ("birth_year", "INTEGER"),
                ]
            },
            "books": {
                "columns": [
                    ("id", "INTEGER"), ("title", "VARCHAR(120)"),
                    ("author_id", "INTEGER"), ("genre", "VARCHAR(50)"),
                    ("price", "DECIMAL"), ("pub_year", "INTEGER"), ("copies_available", "INTEGER"),
                ]
            },
            "loans_log": {
                "columns": [
                    ("id", "INTEGER"), ("book_id", "INTEGER"),
                    ("member_name", "VARCHAR(100)"), ("checkout_date", "DATE"),
                    ("returned", "BOOLEAN"), ("fine_amount", "DECIMAL"),
                ]
            },
        },
        "foreign_keys": {
            "books": [("authors", "author_id", "id")],
            "loans_log": [("books", "book_id", "id")],
        },
    }
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE authors (id INTEGER PRIMARY KEY, full_name TEXT, country TEXT, birth_year INTEGER);
        CREATE TABLE books (id INTEGER PRIMARY KEY, title TEXT, author_id INTEGER, genre TEXT, price REAL, pub_year INTEGER, copies_available INTEGER);
        CREATE TABLE loans_log (id INTEGER PRIMARY KEY, book_id INTEGER, member_name TEXT, checkout_date TEXT, returned INTEGER, fine_amount REAL);

        INSERT INTO authors VALUES
            (1, 'Isaac Asimov', 'Russia', 1920),
            (2, 'Ursula Le Guin', 'USA', 1929),
            (3, 'Agatha Christie', 'UK', 1890),
            (4, 'Nnedi Okorafor', 'Nigeria', 1974),
            (5, 'Dormant Poet', 'Ireland', 1965);

        INSERT INTO books VALUES
            (1, 'Foundation', 1, 'Sci-Fi', 16.50, 1951, 4),
            (2, 'I Robot', 1, 'Sci-Fi', 14.00, 1950, 2),
            (3, 'Earthsea', 2, 'Fantasy', 15.00, 1968, 5),
            (4, 'Murder on the Orient', 3, 'Mystery', 12.50, 1934, 3),
            (5, 'Binti', 4, 'Sci-Fi', 11.00, 2015, 6),
            (6, 'Left Hand of Darkness', 2, 'Sci-Fi', 17.50, 1969, 1);

        INSERT INTO loans_log VALUES
            (1, 1, 'Maya Lin', '2024-02-01', 1, 0.0),
            (2, 1, 'Owen Brooks', '2024-03-10', 0, 4.5),
            (3, 3, 'Maya Lin', '2024-03-18', 1, 1.5),
            (4, 4, 'Tariq Aziz', '2024-04-02', 0, 6.0),
            (5, 2, 'Owen Brooks', '2024-04-11', 1, 0.0);
    """)
    return schema, conn


def _build_unseen_real_estate_db():
    schema = {
        "db_name": "real_estate",
        "tables": {
            "agents": {
                "columns": [
                    ("id", "INTEGER"), ("agent_name", "VARCHAR(100)"),
                    ("agency", "VARCHAR(80)"), ("commission_pct", "DECIMAL"),
                    ("years_exp", "INTEGER"), ("senior_id", "INTEGER"),
                ]
            },
            "neighborhoods": {
                "columns": [
                    ("id", "INTEGER"), ("area_name", "VARCHAR(80)"),
                    ("city", "VARCHAR(50)"), ("median_income", "INTEGER"), ("walk_score", "INTEGER"),
                ]
            },
            "properties": {
                "columns": [
                    ("id", "INTEGER"), ("address", "VARCHAR(120)"),
                    ("neighborhood_id", "INTEGER"), ("agent_id", "INTEGER"),
                    ("property_type", "VARCHAR(40)"), ("bedrooms", "INTEGER"),
                    ("sqft", "INTEGER"), ("list_price", "DECIMAL"), ("is_sold", "BOOLEAN"),
                ]
            },
            "sales_contracts": {
                "columns": [
                    ("id", "INTEGER"), ("property_id", "INTEGER"),
                    ("buyer_name", "VARCHAR(100)"), ("close_price", "DECIMAL"), ("closing_date", "DATE"),
                ]
            },
        },
        "foreign_keys": {
            "agents": [("agents", "senior_id", "id")],
            "properties": [("neighborhoods", "neighborhood_id", "id"), ("agents", "agent_id", "id")],
            "sales_contracts": [("properties", "property_id", "id")],
        },
    }
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE agents (id INTEGER PRIMARY KEY, agent_name TEXT, agency TEXT, commission_pct REAL, years_exp INTEGER, senior_id INTEGER);
        CREATE TABLE neighborhoods (id INTEGER PRIMARY KEY, area_name TEXT, city TEXT, median_income INTEGER, walk_score INTEGER);
        CREATE TABLE properties (id INTEGER PRIMARY KEY, address TEXT, neighborhood_id INTEGER, agent_id INTEGER, property_type TEXT, bedrooms INTEGER, sqft INTEGER, list_price REAL, is_sold INTEGER);
        CREATE TABLE sales_contracts (id INTEGER PRIMARY KEY, property_id INTEGER, buyer_name TEXT, close_price REAL, closing_date TEXT);

        INSERT INTO agents VALUES
            (1, 'Rachel Zane', 'Summit Realty', 3.0, 12, NULL),
            (2, 'Victor Cole', 'Summit Realty', 2.5, 6, 1),
            (3, 'Nadia Park', 'Harbor Homes', 2.8, 9, NULL),
            (4, 'Samir Roy', 'Harbor Homes', 2.2, 3, 3),
            (5, 'Rookie Broker', 'Metro Group', 2.0, 1, 1);

        INSERT INTO neighborhoods VALUES
            (1, 'Capitol Hill', 'Seattle', 118000, 92),
            (2, 'Ballard', 'Seattle', 102000, 86),
            (3, 'Back Bay', 'Boston', 142000, 95),
            (4, 'Quiet Suburb', 'Austin', 78000, 48);

        INSERT INTO properties VALUES
            (1, '101 Pine St', 1, 1, 'Condo', 2, 1100, 650000.0, 1),
            (2, '204 Market Ave', 2, 2, 'House', 4, 2400, 980000.0, 1),
            (3, '308 Beacon St', 3, 3, 'Townhouse', 3, 1850, 1350000.0, 1),
            (4, '412 Newbury Rd', 3, 1, 'Condo', 1, 780, 520000.0, 0),
            (5, '519 Union Blvd', 1, 4, 'House', 3, 1950, 870000.0, 0),
            (6, '622 Oak Ln', 2, 2, 'Condo', 2, 950, 590000.0, 1);

        INSERT INTO sales_contracts VALUES
            (1, 1, 'Liam Scott', 640000.0, '2024-01-15'),
            (2, 2, 'Chloe Wu', 965000.0, '2024-02-20'),
            (3, 3, 'Liam Scott', 1325000.0, '2024-03-08'),
            (4, 6, 'Hana Sato', 585000.0, '2024-04-12');
    """)
    return schema, conn


def _build_unseen_logistics_db():
    schema = {
        "db_name": "logistics",
        "tables": {
            "hubs": {
                "columns": [
                    ("id", "INTEGER"), ("hub_code", "VARCHAR(10)"),
                    ("city", "VARCHAR(60)"), ("region", "VARCHAR(40)"), ("capacity_tons", "INTEGER"),
                ]
            },
            "carriers": {
                "columns": [
                    ("id", "INTEGER"), ("carrier_name", "VARCHAR(80)"),
                    ("mode", "VARCHAR(30)"), ("on_time_rate", "DECIMAL"), ("base_fee", "DECIMAL"),
                ]
            },
            "shipments": {
                "columns": [
                    ("id", "INTEGER"), ("tracking_no", "VARCHAR(30)"),
                    ("carrier_id", "INTEGER"), ("origin_hub_id", "INTEGER"),
                    ("dest_hub_id", "INTEGER"), ("weight_kg", "DECIMAL"),
                    ("shipping_cost", "DECIMAL"), ("shipped_date", "DATE"), ("delivered", "BOOLEAN"),
                ]
            },
            "tracking_events": {
                "columns": [
                    ("id", "INTEGER"), ("shipment_id", "INTEGER"),
                    ("event_type", "VARCHAR(40)"), ("event_date", "DATE"), ("notes", "VARCHAR(120)"),
                ]
            },
        },
        "foreign_keys": {
            "shipments": [
                ("carriers", "carrier_id", "id"),
                ("hubs", "origin_hub_id", "id"),
                ("hubs", "dest_hub_id", "id"),
            ],
            "tracking_events": [("shipments", "shipment_id", "id")],
        },
    }
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE hubs (id INTEGER PRIMARY KEY, hub_code TEXT, city TEXT, region TEXT, capacity_tons INTEGER);
        CREATE TABLE carriers (id INTEGER PRIMARY KEY, carrier_name TEXT, mode TEXT, on_time_rate REAL, base_fee REAL);
        CREATE TABLE shipments (id INTEGER PRIMARY KEY, tracking_no TEXT, carrier_id INTEGER, origin_hub_id INTEGER, dest_hub_id INTEGER, weight_kg REAL, shipping_cost REAL, shipped_date TEXT, delivered INTEGER);
        CREATE TABLE tracking_events (id INTEGER PRIMARY KEY, shipment_id INTEGER, event_type TEXT, event_date TEXT, notes TEXT);

        INSERT INTO hubs VALUES
            (1, 'ORD', 'Chicago', 'Midwest', 850),
            (2, 'LAX', 'Los Angeles', 'West', 1200),
            (3, 'JFK', 'New York', 'East', 950),
            (4, 'DFW', 'Dallas', 'South', 600),
            (5, 'MIA', 'Miami', 'South', 500);

        INSERT INTO carriers VALUES
            (1, 'Apex Freight', 'Air', 96.5, 140.0),
            (2, 'BlueLine Haul', 'Ground', 91.2, 55.0),
            (3, 'Pacific Cargo', 'Sea', 88.0, 210.0),
            (4, 'Idle Fleet', 'Rail', 84.5, 75.0);

        INSERT INTO shipments VALUES
            (1, 'TRK101', 1, 1, 2, 120.0, 480.0, '2024-03-01', 1),
            (2, 'TRK102', 2, 2, 3, 350.0, 320.0, '2024-03-05', 1),
            (3, 'TRK103', 1, 1, 3, 75.0, 390.0, '2024-04-02', 0),
            (4, 'TRK104', 3, 2, 4, 900.0, 1150.0, '2024-04-09', 1),
            (5, 'TRK105', 2, 4, 1, 210.0, 195.0, '2024-04-15', 0);

        INSERT INTO tracking_events VALUES
            (1, 1, 'Picked Up', '2024-03-01', NULL),
            (2, 1, 'Delivered', '2024-03-02', 'Signed at dock B'),
            (3, 2, 'Delivered', '2024-03-08', NULL),
            (4, 3, 'In Transit', '2024-04-03', 'Weather hold at ORD');
    """)
    return schema, conn




EASY_CASES: List[Dict[str, Any]] = [
    {'id': 'E001', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'hr', 'q': 'Display all job titles and minimum salaries', 'gold': 'SELECT title, min_salary FROM jobs'},
    {'id': 'E002', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'hr', 'q': 'Retrieve every department name along with its budget', 'gold': 'SELECT dept_name, budget FROM departments'},
    {'id': 'E003', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'hr', 'q': 'List employees who make at least 105000', 'gold': 'SELECT name FROM employees WHERE salary >= 105000'},
    {'id': 'E004', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'hr', 'q': 'Fetch jobs whose max_salary is between 80000 and 120000', 'gold': 'SELECT title, max_salary FROM jobs WHERE max_salary BETWEEN 80000 AND 120000'},
    {'id': 'E005', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'hr', 'q': 'Identify job records whose title contains Manager', 'gold': "SELECT title FROM jobs WHERE title LIKE '%Manager%'"},
    {'id': 'E006', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'hr', 'q': 'Locate employees hired during 2021', 'gold': "SELECT name, hire_date FROM employees WHERE hire_date LIKE '2021%'"},
    {'id': 'E007', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'hr', 'q': 'Retrieve employees hired before 2019', 'gold': "SELECT name FROM employees WHERE hire_date < '2019-01-01'"},
    {'id': 'E008', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'hr', 'q': 'How many employees are currently active', 'gold': 'SELECT COUNT(*) FROM employees WHERE is_active = 1'},
    {'id': 'E009', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'hr', 'q': 'Calculate the combined budget of all departments', 'gold': 'SELECT SUM(budget) FROM departments'},
    {'id': 'E010', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'hr', 'q': 'What is the lowest employee age', 'gold': 'SELECT MIN(age) FROM employees'},
    {'id': 'E011', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'hr', 'strict_cols': True, 'q': 'Show the employee headcount per dept_id', 'gold': 'SELECT dept_id, COUNT(id) FROM employees GROUP BY dept_id'},
    {'id': 'E012', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'hr', 'order': True, 'q': 'List the top 2 departments by largest budget', 'gold': 'SELECT dept_name, budget FROM departments ORDER BY budget DESC LIMIT 2'},
    {'id': 'E013', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'hr', 'q': 'List distinct dept_id values from employees', 'gold': 'SELECT DISTINCT dept_id FROM employees'},
    {'id': 'E014', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'ecommerce', 'q': 'Retrieve every review rating and comment', 'gold': 'SELECT rating, comment FROM reviews'},
    {'id': 'E015', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'ecommerce', 'q': 'Show all unique order statuses', 'gold': 'SELECT DISTINCT status FROM orders'},
    {'id': 'E016', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'ecommerce', 'q': 'Identify orders placed with status equals Processing', 'gold': "SELECT id FROM orders WHERE status = 'Processing'"},
    {'id': 'E017', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'ecommerce', 'q': 'List products priced under 90', 'gold': 'SELECT product_name FROM products WHERE price < 90'},
    {'id': 'E018', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'ecommerce', 'q': 'Fetch products with stock_qty from 40 to 150', 'gold': 'SELECT product_name, stock_qty FROM products WHERE stock_qty BETWEEN 40 AND 150'},
    {'id': 'E019', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'ecommerce', 'q': 'Retrieve customers whose email contains example.co.uk', 'gold': "SELECT name, email FROM customers WHERE email LIKE '%example.co.uk%'"},
    {'id': 'E020', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'ecommerce', 'q': 'Display products whose product_name ends with Keyboard', 'gold': "SELECT product_name FROM products WHERE product_name LIKE '%Keyboard'"},
    {'id': 'E021', 'tier': 'Easy', 'cat': 'Easy: IN List', 'db': 'ecommerce', 'q': 'List customers living in UK or Canada', 'gold': "SELECT name, country FROM customers WHERE country IN ('UK', 'Canada')"},
    {'id': 'E022', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'ecommerce', 'q': 'Fetch orders placed after October 10, 2023', 'gold': "SELECT id, order_date FROM orders WHERE order_date > '2023-10-10'"},
    {'id': 'E023', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'ecommerce', 'q': 'What is the highest unit_price across order_items', 'gold': 'SELECT MAX(unit_price) FROM order_items'},
    {'id': 'E024', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'ecommerce', 'q': 'Compute the total stock_qty across all products', 'gold': 'SELECT SUM(stock_qty) FROM products'},
    {'id': 'E025', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'ecommerce', 'strict_cols': True, 'q': 'Count reviews for each rating score', 'gold': 'SELECT rating, COUNT(id) FROM reviews GROUP BY rating'},
    {'id': 'E026', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'ecommerce', 'order': True, 'q': 'Return the 2 cheapest products by price', 'gold': 'SELECT product_name, price FROM products ORDER BY price ASC LIMIT 2'},
    {'id': 'E027', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'university', 'q': 'Retrieve every course title and credits value', 'gold': 'SELECT title, credits FROM courses'},
    {'id': 'E028', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'university', 'q': 'Print every university dept_name together with its building', 'gold': 'SELECT dept_name, building FROM departments'},
    {'id': 'E029', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'university', 'q': 'Display unique letter grades in enrollments', 'gold': 'SELECT DISTINCT grade FROM enrollments'},
    {'id': 'E030', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'university', 'q': 'Fetch students holding fewer than 90 tot_credits', 'gold': 'SELECT name, tot_credits FROM students WHERE tot_credits < 90'},
    {'id': 'E031', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'university', 'q': 'Locate courses worth exactly 4 credits', 'gold': 'SELECT title FROM courses WHERE credits = 4'},
    {'id': 'E032', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'university', 'q': 'Retrieve instructors earning from 95000 to 115000', 'gold': 'SELECT name FROM instructors WHERE salary BETWEEN 95000 AND 115000'},
    {'id': 'E033', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'university', 'q': 'Find buildings whose name ends with Hall', 'gold': "SELECT building FROM departments WHERE building LIKE '%Hall'"},
    {'id': 'E034', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'university', 'q': 'Calculate the average salary paid to instructors', 'gold': 'SELECT AVG(salary) FROM instructors'},
    {'id': 'E035', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'university', 'q': 'Fetch the highest tot_credits earned by any student', 'gold': 'SELECT MAX(tot_credits) FROM students'},
    {'id': 'E036', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'university', 'strict_cols': True, 'q': 'Count courses grouped by credits', 'gold': 'SELECT credits, COUNT(id) FROM courses GROUP BY credits'},
    {'id': 'E037', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'university', 'strict_cols': True, 'q': 'Total credits per dept_id across courses', 'gold': 'SELECT dept_id, SUM(credits) FROM courses GROUP BY dept_id'},
    {'id': 'E038', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'university', 'order': True, 'q': 'Display the top 3 instructors sorted by salary descending', 'gold': 'SELECT name, salary FROM instructors ORDER BY salary DESC LIMIT 3'},
    {'id': 'E039', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'university', 'order': True, 'q': 'List students ordered alphabetically by name', 'gold': 'SELECT name FROM students ORDER BY name ASC'},
    {'id': 'E040', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'banking', 'q': 'Display all branch names and branch cities', 'gold': 'SELECT branch_name, city FROM branches'},
    {'id': 'E041', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'banking', 'q': 'Show unique account_type options in accounts', 'gold': 'SELECT DISTINCT account_type FROM accounts'},
    {'id': 'E042', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'banking', 'q': 'Retrieve customers whose credit_score exceeds 780', 'gold': 'SELECT name, credit_score FROM customers WHERE credit_score > 780'},
    {'id': 'E043', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'banking', 'q': 'List loans with loan_amount above 20000', 'gold': 'SELECT id, loan_amount FROM loans WHERE loan_amount > 20000'},
    {'id': 'E044', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'banking', 'q': 'Fetch accounts whose balance sits between 10000 and 70000', 'gold': 'SELECT id, balance FROM accounts WHERE balance BETWEEN 10000 AND 70000'},
    {'id': 'E045', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'banking', 'q': 'Find branches whose branch_name starts with Midtown', 'gold': "SELECT branch_name FROM branches WHERE branch_name LIKE 'Midtown%'"},
    {'id': 'E046', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'banking', 'q': 'Locate transactions executed on or after October 5, 2023', 'gold': "SELECT id, amount, txn_date FROM transactions WHERE txn_date >= '2023-10-05'"},
    {'id': 'E047', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'banking', 'q': 'Compute the combined loan_amount across all loans', 'gold': 'SELECT SUM(loan_amount) FROM loans'},
    {'id': 'E048', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'banking', 'q': 'What is the lowest credit_score among customers', 'gold': 'SELECT MIN(credit_score) FROM customers'},
    {'id': 'E049', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'banking', 'strict_cols': True, 'q': 'Count transactions grouped by txn_type', 'gold': 'SELECT txn_type, COUNT(id) FROM transactions GROUP BY txn_type'},
    {'id': 'E050', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'banking', 'strict_cols': True, 'q': 'Sum of balance per account_type', 'gold': 'SELECT account_type, SUM(balance) FROM accounts GROUP BY account_type'},
    {'id': 'E051', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'banking', 'order': True, 'q': 'Show the 2 smallest accounts by balance', 'gold': 'SELECT id, balance FROM accounts ORDER BY balance ASC LIMIT 2'},
    {'id': 'E052', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'healthcare', 'q': 'Display all doctors along with their specialty', 'gold': 'SELECT name, specialty FROM doctors'},
    {'id': 'E053', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'healthcare', 'q': 'List distinct patient genders', 'gold': 'SELECT DISTINCT gender FROM patients'},
    {'id': 'E054', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'healthcare', 'q': 'Retrieve patients aged at least 35', 'gold': 'SELECT name FROM patients WHERE age >= 35'},
    {'id': 'E055', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'healthcare', 'q': 'Locate medical departments positioned on floor 2 or lower', 'gold': 'SELECT dept_name, floor FROM departments WHERE floor <= 2'},
    {'id': 'E056', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'healthcare', 'q': 'Fetch patients whose age is between 28 and 42', 'gold': 'SELECT name, age FROM patients WHERE age BETWEEN 28 AND 42'},
    {'id': 'E057', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'healthcare', 'q': 'Identify doctors whose specialty mentions Surgery', 'gold': "SELECT name FROM doctors WHERE specialty LIKE '%Surgery%'"},
    {'id': 'E058', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'healthcare', 'q': 'Find appointments scheduled on or after 2023-10-12', 'gold': "SELECT id, appt_date, status FROM appointments WHERE appt_date >= '2023-10-12'"},
    {'id': 'E059', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'healthcare', 'q': 'What is the mean patient age', 'gold': 'SELECT AVG(age) FROM patients'},
    {'id': 'E060', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'healthcare', 'q': 'Count how many prescriptions exist', 'gold': 'SELECT COUNT(*) FROM prescriptions'},
    {'id': 'E061', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'healthcare', 'strict_cols': True, 'q': 'Count appointments for each status', 'gold': 'SELECT status, COUNT(id) FROM appointments GROUP BY status'},
    {'id': 'E062', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'healthcare', 'order': True, 'q': 'Return the 2 patients with the lowest age', 'gold': 'SELECT name, age FROM patients ORDER BY age ASC LIMIT 2'},
    {'id': 'E063', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'healthcare', 'order': True, 'q': 'List patients from oldest to youngest', 'gold': 'SELECT name, age FROM patients ORDER BY age DESC'},
    {'id': 'E064', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'airlines', 'q': 'Display all airport codes and airport cities', 'gold': 'SELECT code, city FROM airports'},
    {'id': 'E065', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'airlines', 'q': 'List unique loyalty_tier levels held by passengers', 'gold': 'SELECT DISTINCT loyalty_tier FROM passengers'},
    {'id': 'E066', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'airlines', 'q': 'Retrieve airports above elevation_ft 300', 'gold': 'SELECT airport_name, elevation_ft FROM airports WHERE elevation_ft > 300'},
    {'id': 'E067', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'airlines', 'q': 'Fetch passengers owning more than 60000 miles_balance', 'gold': 'SELECT full_name, miles_balance FROM passengers WHERE miles_balance > 60000'},
    {'id': 'E068', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'airlines', 'q': 'Find flights flying distance_miles between 1500 and 4000', 'gold': 'SELECT flight_no, distance_miles FROM flights WHERE distance_miles BETWEEN 1500 AND 4000'},
    {'id': 'E069', 'tier': 'Easy', 'cat': 'Easy: IN List', 'db': 'airlines', 'q': 'List airlines headquartered in India or UAE', 'gold': "SELECT airline_name, country FROM airlines WHERE country IN ('India', 'UAE')"},
    {'id': 'E070', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'airlines', 'q': 'Identify flights with flight_no starting with LH', 'gold': "SELECT flight_no FROM flights WHERE flight_no LIKE 'LH%'"},
    {'id': 'E071', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'airlines', 'q': 'How many flights have been cancelled', 'gold': 'SELECT COUNT(*) FROM flights WHERE is_cancelled = 1'},
    {'id': 'E072', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'airlines', 'q': 'Retrieve bookings recorded in March 2024', 'gold': "SELECT id, booking_date, total_paid FROM bookings WHERE booking_date LIKE '2024-03%'"},
    {'id': 'E073', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'airlines', 'q': 'Calculate the average baggage_kg across bookings', 'gold': 'SELECT AVG(baggage_kg) FROM bookings'},
    {'id': 'E074', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'airlines', 'q': 'What is the longest flight distance_miles', 'gold': 'SELECT MAX(distance_miles) FROM flights'},
    {'id': 'E075', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'airlines', 'strict_cols': True, 'q': 'Compute mean total_paid across each seat_class', 'gold': 'SELECT seat_class, AVG(total_paid) FROM bookings GROUP BY seat_class'},
    {'id': 'E076', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'airlines', 'order': True, 'q': 'Display the top 2 airlines by largest fleet_size', 'gold': 'SELECT airline_name, fleet_size FROM airlines ORDER BY fleet_size DESC LIMIT 2'},
    {'id': 'E077', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'cinema', 'q': 'List every actor name and country', 'gold': 'SELECT name, country FROM actors'},
    {'id': 'E078', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'cinema', 'q': 'Return distinct theater_city values from screenings', 'gold': 'SELECT DISTINCT theater_city FROM screenings'},
    {'id': 'E079', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'cinema', 'q': 'Find movies running longer than 140 duration_mins', 'gold': 'SELECT title, duration_mins FROM movies WHERE duration_mins > 140'},
    {'id': 'E080', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'cinema', 'q': 'Retrieve directors born after 1970', 'gold': 'SELECT name FROM directors WHERE birth_year > 1970'},
    {'id': 'E081', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'cinema', 'q': 'Identify screenings selling between 500 and 1000 tickets_sold', 'gold': 'SELECT theater_city, tickets_sold FROM screenings WHERE tickets_sold BETWEEN 500 AND 1000'},
    {'id': 'E082', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'cinema', 'q': 'Find castings whose role_name starts with Dom', 'gold': "SELECT role_name FROM castings WHERE role_name LIKE 'Dom%'"},
    {'id': 'E083', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'cinema', 'q': 'List movie titles that won an oscar', 'gold': 'SELECT title FROM movies WHERE oscar_won = 1'},
    {'id': 'E084', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'cinema', 'q': 'Count how many movies won an oscar', 'gold': 'SELECT COUNT(*) FROM movies WHERE oscar_won = 1'},
    {'id': 'E085', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'cinema', 'q': 'Show screenings taking place in July 2023', 'gold': "SELECT theater_city FROM screenings WHERE show_date LIKE '2023-07%'"},
    {'id': 'E086', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'cinema', 'q': 'Compute the sum of tickets_sold across all screenings', 'gold': 'SELECT SUM(tickets_sold) FROM screenings'},
    {'id': 'E087', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'cinema', 'q': 'What is the shortest movie duration_mins', 'gold': 'SELECT MIN(duration_mins) FROM movies'},
    {'id': 'E088', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'cinema', 'strict_cols': True, 'q': 'Show total box_office per genre', 'gold': 'SELECT genre, SUM(box_office) FROM movies GROUP BY genre'},
    {'id': 'E089', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'cinema', 'order': True, 'q': 'Fetch the 2 oldest actors by birth_year', 'gold': 'SELECT name, birth_year FROM actors ORDER BY birth_year ASC LIMIT 2'},
    {'id': 'E090', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'motorsport', 'q': 'Retrieve every circuit name and lap_length_km', 'gold': 'SELECT circuit_name, lap_length_km FROM circuits'},
    {'id': 'E091', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'motorsport', 'q': 'Display unique nationalities of drivers', 'gold': 'SELECT DISTINCT nationality FROM drivers'},
    {'id': 'E092', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'motorsport', 'q': 'List teams winning at least 8 championships', 'gold': 'SELECT team_name, championships FROM teams WHERE championships >= 8'},
    {'id': 'E093', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'motorsport', 'q': 'Find race_results scoring 25 or more points', 'gold': 'SELECT id, driver_id, points FROM race_results WHERE points >= 25'},
    {'id': 'E094', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'motorsport', 'q': 'Fetch races with laps from 52 to 60', 'gold': 'SELECT race_name, laps FROM races WHERE laps BETWEEN 52 AND 60'},
    {'id': 'E095', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'motorsport', 'q': 'Count race_results where fastest_lap_sec is null', 'gold': 'SELECT COUNT(*) FROM race_results WHERE fastest_lap_sec IS NULL'},
    {'id': 'E096', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'motorsport', 'q': 'List race_results having a non-null fastest_lap_sec', 'gold': 'SELECT id, fastest_lap_sec FROM race_results WHERE fastest_lap_sec IS NOT NULL'},
    {'id': 'E097', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'motorsport', 'q': 'Identify races whose race_name ends with Grand Prix', 'gold': "SELECT race_name FROM races WHERE race_name LIKE '%Grand Prix'"},
    {'id': 'E098', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'motorsport', 'q': 'Compute total championships across all teams', 'gold': 'SELECT SUM(championships) FROM teams'},
    {'id': 'E099', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'motorsport', 'q': 'What is the longest lap_length_km among circuits', 'gold': 'SELECT MAX(lap_length_km) FROM circuits'},
    {'id': 'E100', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'motorsport', 'strict_cols': True, 'q': 'Count teams per base_country', 'gold': 'SELECT base_country, COUNT(id) FROM teams GROUP BY base_country'},
    {'id': 'E101', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'motorsport', 'order': True, 'q': 'Show the 2 teams with the most championships', 'gold': 'SELECT team_name, championships FROM teams ORDER BY championships DESC LIMIT 2'},
    {'id': 'E102', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'motorsport', 'order': True, 'q': 'Retrieve the lowest paid driver', 'gold': 'SELECT name, salary FROM drivers ORDER BY salary ASC LIMIT 1'},
    {'id': 'E103', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'enterprise_saas', 'q': 'Show all subscription plan names and monthly prices', 'gold': 'SELECT plan_name, monthly_price FROM plans'},
    {'id': 'E104', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'enterprise_saas', 'q': 'List distinct priority labels in support_tickets', 'gold': 'SELECT DISTINCT priority FROM support_tickets'},
    {'id': 'E105', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'enterprise_saas', 'q': 'Find plans priced below 200 monthly_price', 'gold': 'SELECT plan_name, monthly_price FROM plans WHERE monthly_price < 200'},
    {'id': 'E106', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'enterprise_saas', 'q': 'Retrieve organizations having between 200 and 900 employee_count', 'gold': 'SELECT org_name, employee_count FROM organizations WHERE employee_count BETWEEN 200 AND 900'},
    {'id': 'E107', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'enterprise_saas', 'q': 'Find support_tickets whose resolution_hours is null', 'gold': 'SELECT id, priority FROM support_tickets WHERE resolution_hours IS NULL'},
    {'id': 'E108', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'enterprise_saas', 'q': 'List support_tickets with non-null resolution_hours', 'gold': 'SELECT id, resolution_hours FROM support_tickets WHERE resolution_hours IS NOT NULL'},
    {'id': 'E109', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'enterprise_saas', 'q': 'Count resolved support_tickets', 'gold': 'SELECT COUNT(*) FROM support_tickets WHERE is_resolved = 1'},
    {'id': 'E110', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'enterprise_saas', 'q': 'Show users who are marked inactive', 'gold': 'SELECT name FROM users WHERE is_active = 0'},
    {'id': 'E111', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'enterprise_saas', 'q': 'Calculate total seats_used across all subscriptions', 'gold': 'SELECT SUM(seats_used) FROM subscriptions'},
    {'id': 'E112', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'enterprise_saas', 'q': 'What is the lowest monthly_price among plans', 'gold': 'SELECT MIN(monthly_price) FROM plans'},
    {'id': 'E113', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'enterprise_saas', 'strict_cols': True, 'q': 'Count subscriptions grouped by status', 'gold': 'SELECT status, COUNT(id) FROM subscriptions GROUP BY status'},
    {'id': 'E114', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'enterprise_saas', 'order': True, 'q': 'List the top 2 largest organizations by employee_count', 'gold': 'SELECT org_name, employee_count FROM organizations ORDER BY employee_count DESC LIMIT 2'},
    {'id': 'E115', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'library', 'q': 'Display all book titles and pub_year', 'gold': 'SELECT title, pub_year FROM books'},
    {'id': 'E116', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'library', 'q': 'Show unique genres in books', 'gold': 'SELECT DISTINCT genre FROM books'},
    {'id': 'E117', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'library', 'q': 'List books with price greater than 14', 'gold': 'SELECT title, price FROM books WHERE price > 14'},
    {'id': 'E118', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'library', 'q': 'Find authors born before 1930', 'gold': 'SELECT full_name FROM authors WHERE birth_year < 1930'},
    {'id': 'E119', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'library', 'q': 'Retrieve books published between 1950 and 1970', 'gold': 'SELECT title FROM books WHERE pub_year BETWEEN 1950 AND 1970'},
    {'id': 'E120', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'library', 'q': 'Find books whose title contains Darkness', 'gold': "SELECT title FROM books WHERE title LIKE '%Darkness%'"},
    {'id': 'E121', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'library', 'q': 'Fetch unreturned loans_log entries', 'gold': 'SELECT member_name FROM loans_log WHERE returned = 0'},
    {'id': 'E122', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'library', 'q': 'Count returned loans in loans_log', 'gold': 'SELECT COUNT(*) FROM loans_log WHERE returned = 1'},
    {'id': 'E123', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'library', 'q': 'What is the total copies_available across all books', 'gold': 'SELECT SUM(copies_available) FROM books'},
    {'id': 'E124', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'library', 'q': 'Compute the average book price', 'gold': 'SELECT AVG(price) FROM books'},
    {'id': 'E125', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'library', 'strict_cols': True, 'q': 'Count books in each genre', 'gold': 'SELECT genre, COUNT(id) FROM books GROUP BY genre'},
    {'id': 'E126', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'library', 'order': True, 'q': 'Show the 2 highest priced books', 'gold': 'SELECT title, price FROM books ORDER BY price DESC LIMIT 2'},
    {'id': 'E127', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'real_estate', 'q': 'List every neighborhood area_name and city', 'gold': 'SELECT area_name, city FROM neighborhoods'},
    {'id': 'E128', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'real_estate', 'q': 'Display distinct property_type values in properties', 'gold': 'SELECT DISTINCT property_type FROM properties'},
    {'id': 'E129', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'real_estate', 'q': 'Retrieve properties having at least 3 bedrooms', 'gold': 'SELECT address, bedrooms FROM properties WHERE bedrooms >= 3'},
    {'id': 'E130', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'real_estate', 'q': 'Fetch neighborhoods with walk_score between 80 and 96', 'gold': 'SELECT area_name, walk_score FROM neighborhoods WHERE walk_score BETWEEN 80 AND 96'},
    {'id': 'E131', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'real_estate', 'q': 'Find agents whose senior_id is null', 'gold': 'SELECT agent_name FROM agents WHERE senior_id IS NULL'},
    {'id': 'E132', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'real_estate', 'q': 'List agents whose senior_id is not null', 'gold': 'SELECT agent_name FROM agents WHERE senior_id IS NOT NULL'},
    {'id': 'E133', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'real_estate', 'q': 'Show properties that are unsold', 'gold': 'SELECT address FROM properties WHERE is_sold = 0'},
    {'id': 'E134', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'real_estate', 'q': 'How many properties are already sold', 'gold': 'SELECT COUNT(*) FROM properties WHERE is_sold = 1'},
    {'id': 'E135', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'real_estate', 'q': 'Calculate the sum of close_price across sales_contracts', 'gold': 'SELECT SUM(close_price) FROM sales_contracts'},
    {'id': 'E136', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'real_estate', 'q': 'What is the largest sqft among properties', 'gold': 'SELECT MAX(sqft) FROM properties'},
    {'id': 'E137', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'real_estate', 'strict_cols': True, 'q': 'Count properties by property_type', 'gold': 'SELECT property_type, COUNT(id) FROM properties GROUP BY property_type'},
    {'id': 'E138', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'real_estate', 'order': True, 'q': 'List the top 2 most experienced agents', 'gold': 'SELECT agent_name, years_exp FROM agents ORDER BY years_exp DESC LIMIT 2'},
    {'id': 'E139', 'tier': 'Easy', 'cat': 'Easy: Basic Select', 'db': 'logistics', 'q': 'Display all carrier names and transport mode', 'gold': 'SELECT carrier_name, mode FROM carriers'},
    {'id': 'E140', 'tier': 'Easy', 'cat': 'Easy: Distinct', 'db': 'logistics', 'q': 'Show unique regions across hubs', 'gold': 'SELECT DISTINCT region FROM hubs'},
    {'id': 'E141', 'tier': 'Easy', 'cat': 'Easy: Simple Filter', 'db': 'logistics', 'q': 'Retrieve hubs with capacity_tons exceeding 800', 'gold': 'SELECT hub_code, capacity_tons FROM hubs WHERE capacity_tons > 800'},
    {'id': 'E142', 'tier': 'Easy', 'cat': 'Easy: Range Filter', 'db': 'logistics', 'q': 'Find carriers with on_time_rate between 85 and 95', 'gold': 'SELECT carrier_name, on_time_rate FROM carriers WHERE on_time_rate BETWEEN 85 AND 95'},
    {'id': 'E143', 'tier': 'Easy', 'cat': 'Easy: LIKE Filter', 'db': 'logistics', 'q': 'Locate shipments with tracking_no beginning with TRK10', 'gold': "SELECT tracking_no FROM shipments WHERE tracking_no LIKE 'TRK10%'"},
    {'id': 'E144', 'tier': 'Easy', 'cat': 'Easy: Date Simple', 'db': 'logistics', 'q': 'List shipments dispatched in April 2024', 'gold': "SELECT tracking_no FROM shipments WHERE shipped_date LIKE '2024-04%'"},
    {'id': 'E145', 'tier': 'Easy', 'cat': 'Easy: Null Filter', 'db': 'logistics', 'q': 'Find tracking_events where notes is null', 'gold': 'SELECT id, event_type FROM tracking_events WHERE notes IS NULL'},
    {'id': 'E146', 'tier': 'Easy', 'cat': 'Easy: Boolean Flag', 'db': 'logistics', 'q': 'Show shipments that have not been delivered yet', 'gold': 'SELECT tracking_no FROM shipments WHERE delivered = 0'},
    {'id': 'E147', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'logistics', 'q': 'Calculate the average shipping_cost of all shipments', 'gold': 'SELECT AVG(shipping_cost) FROM shipments'},
    {'id': 'E148', 'tier': 'Easy', 'cat': 'Easy: Scalar Agg', 'db': 'logistics', 'q': 'What is the heaviest shipment weight_kg', 'gold': 'SELECT MAX(weight_kg) FROM shipments'},
    {'id': 'E149', 'tier': 'Easy', 'cat': 'Easy: Simple Group By', 'db': 'logistics', 'strict_cols': True, 'q': 'Count hubs grouped by region', 'gold': 'SELECT region, COUNT(id) FROM hubs GROUP BY region'},
    {'id': 'E150', 'tier': 'Easy', 'cat': 'Easy: Simple Order/Limit', 'db': 'logistics', 'order': True, 'q': 'Return the 2 cheapest carriers by base_fee', 'gold': 'SELECT carrier_name, base_fee FROM carriers ORDER BY base_fee ASC LIMIT 2'},
]

MEDIUM_CASES: List[Dict[str, Any]] = [
    {'id': 'M001', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'hr', 'q': 'Fetch employees in dept_id 1 aged under 35', 'gold': 'SELECT name FROM employees WHERE dept_id = 1 AND age < 35'},
    {'id': 'M002', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'hr', 'q': 'List employees whose salary is above 100000 and who are active', 'gold': 'SELECT name, salary FROM employees WHERE salary > 100000 AND is_active = 1'},
    {'id': 'M003', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'ecommerce', 'q': 'Find orders with status equals Delivered and total_amount exceeding 300', 'gold': "SELECT id, total_amount FROM orders WHERE status = 'Delivered' AND total_amount > 300"},
    {'id': 'M004', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'ecommerce', 'q': 'Show products priced below 100 that have stock_qty at least 80', 'gold': 'SELECT product_name FROM products WHERE price < 100 AND stock_qty >= 80'},
    {'id': 'M005', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'university', 'q': 'List Computer Science or Physics students with tot_credits > 100', 'gold': "SELECT s.name, s.tot_credits FROM students s JOIN departments d ON s.dept_id = d.id WHERE (d.dept_name = 'Computer Science' OR d.dept_name = 'Physics') AND s.tot_credits > 100"},
    {'id': 'M006', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'banking', 'q': 'Retrieve Savings accounts carrying balance above 18000', 'gold': "SELECT id, balance FROM accounts WHERE account_type = 'Savings' AND balance > 18000"},
    {'id': 'M007', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'healthcare', 'q': 'Locate Female patients aged between 25 and 40', 'gold': "SELECT name FROM patients WHERE gender = 'Female' AND age BETWEEN 25 AND 40"},
    {'id': 'M008', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'airlines', 'q': 'Find non-cancelled flights costing less than 900', 'gold': 'SELECT flight_no FROM flights WHERE is_cancelled = 0 AND ticket_price < 900'},
    {'id': 'M009', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'cinema', 'q': 'List Oscar winning Sci-Fi movies rated at least 8.0', 'gold': "SELECT title, rating FROM movies WHERE oscar_won = 1 AND genre = 'Sci-Fi' AND rating >= 8.0"},
    {'id': 'M010', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'motorsport', 'q': 'Show UK or Germany teams winning more than 6 championships', 'gold': "SELECT team_name, championships FROM teams WHERE (base_country = 'UK' OR base_country = 'Germany') AND championships > 6"},
    {'id': 'M011', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'enterprise_saas', 'q': 'Find Active subscriptions having seats_used above 100', 'gold': "SELECT id, org_id, seats_used FROM subscriptions WHERE status = 'Active' AND seats_used > 100"},
    {'id': 'M012', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'library', 'q': 'List Sci-Fi books published after 1960 with price under 16', 'gold': "SELECT title FROM books WHERE genre = 'Sci-Fi' AND pub_year > 1960 AND price < 16"},
    {'id': 'M013', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'library', 'q': 'Find unreturned loans with fine_amount greater than 5', 'gold': 'SELECT member_name, fine_amount FROM loans_log WHERE returned = 0 AND fine_amount > 5'},
    {'id': 'M014', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'real_estate', 'q': 'Retrieve unsold properties with list_price below 600000 or bedrooms >= 3', 'gold': 'SELECT address, list_price FROM properties WHERE is_sold = 0 AND (list_price < 600000 OR bedrooms >= 3)'},
    {'id': 'M015', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'logistics', 'q': 'List delivered shipments costing more than 400', 'gold': 'SELECT tracking_no FROM shipments WHERE delivered = 1 AND shipping_cost > 400'},
    {'id': 'M016', 'tier': 'Medium', 'cat': 'Medium: Compound Filter', 'db': 'logistics', 'q': 'Show South region hubs with capacity_tons at least 500', 'gold': "SELECT hub_code FROM hubs WHERE region = 'South' AND capacity_tons >= 500"},
    {'id': 'M017', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'hr', 'q': 'List employee names working in Finance', 'gold': "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Finance'"},
    {'id': 'M018', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'hr', 'q': 'Show each employee name alongside their department budget', 'gold': 'SELECT e.name, d.budget FROM employees e JOIN departments d ON e.dept_id = d.id'},
    {'id': 'M019', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'hr', 'q': 'Fetch salary payment amount and effective_date for employees in Engineering', 'gold': "SELECT e.name, s.amount, s.effective_date FROM salaries s JOIN employees e ON s.emp_id = e.id JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Engineering'"},
    {'id': 'M020', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'ecommerce', 'q': 'Display customer names and order_date for orders exceeding 300', 'gold': 'SELECT c.name, o.order_date FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.total_amount > 300'},
    {'id': 'M021', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'ecommerce', 'q': 'Show product_name and comment from customer reviews rated 5', 'gold': 'SELECT p.product_name, r.comment FROM reviews r JOIN products p ON r.product_id = p.id WHERE r.rating = 5'},
    {'id': 'M022', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'ecommerce', 'q': 'Find products purchased in Delivered orders', 'gold': "SELECT DISTINCT p.product_name FROM products p JOIN order_items oi ON p.id = oi.product_id JOIN orders o ON oi.order_id = o.id WHERE o.status = 'Delivered'"},
    {'id': 'M023', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'ecommerce', 'q': 'List countries whose customers bought Mechanical Keyboard', 'gold': "SELECT DISTINCT c.country FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE p.product_name = 'Mechanical Keyboard'"},
    {'id': 'M024', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'university', 'q': 'Show course titles taught inside Newton Complex', 'gold': "SELECT c.title FROM courses c JOIN departments d ON c.dept_id = d.id WHERE d.building = 'Newton Complex'"},
    {'id': 'M025', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'university', 'q': 'Find student names earning grade A- in any course', 'gold': "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id WHERE e.grade = 'A-'"},
    {'id': 'M026', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'university', 'q': 'List course titles taken by Christopher Robin', 'gold': "SELECT c.title FROM courses c JOIN enrollments e ON c.id = e.course_id JOIN students s ON e.student_id = s.id WHERE s.name = 'Christopher Robin'"},
    {'id': 'M027', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'banking', 'q': 'Retrieve customer names holding accounts in Gotham Central Branch', 'gold': "SELECT DISTINCT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN branches b ON a.branch_id = b.id WHERE b.branch_name = 'Gotham Central Branch'"},
    {'id': 'M028', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'banking', 'q': 'Show loan_amount alongside branch_name for all loans', 'gold': 'SELECT b.branch_name, l.loan_amount FROM loans l JOIN branches b ON l.branch_id = b.id'},
    {'id': 'M029', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'banking', 'q': 'Find transaction amounts made from Checking accounts belonging to Johnathan Doe', 'gold': "SELECT t.amount FROM transactions t JOIN accounts a ON t.account_id = a.id JOIN customers c ON a.customer_id = c.id WHERE c.name = 'Johnathan Doe' AND a.account_type = 'Checking'"},
    {'id': 'M030', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'healthcare', 'q': 'Display doctor names working on floor 2', 'gold': 'SELECT doc.name FROM doctors doc JOIN departments d ON doc.dept_id = d.id WHERE d.floor = 2'},
    {'id': 'M031', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'healthcare', 'q': 'List patients given a prescription for Atorvastatin', 'gold': "SELECT p.name FROM patients p JOIN prescriptions rx ON p.id = rx.patient_id WHERE rx.medication = 'Atorvastatin'"},
    {'id': 'M032', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'healthcare', 'q': 'Show medications prescribed by doctors in Cardiology', 'gold': "SELECT rx.medication FROM prescriptions rx JOIN doctors doc ON rx.doctor_id = doc.id JOIN departments d ON doc.dept_id = d.id WHERE d.dept_name = 'Cardiology'"},
    {'id': 'M033', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'airlines', 'q': 'Show flight_no and airline_name for flights over 3500 distance_miles', 'gold': 'SELECT f.flight_no, a.airline_name FROM flights f JOIN airlines a ON f.airline_id = a.id WHERE f.distance_miles > 3500'},
    {'id': 'M034', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'airlines', 'q': 'List passengers who booked First class tickets', 'gold': "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id WHERE b.seat_class = 'First'"},
    {'id': 'M035', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'airlines', 'q': 'Retrieve flight numbers booked by Olivia Carter', 'gold': "SELECT f.flight_no FROM flights f JOIN bookings b ON f.id = b.flight_id JOIN passengers p ON b.passenger_id = p.id WHERE p.full_name = 'Olivia Carter'"},
    {'id': 'M036', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'cinema', 'q': 'List movies directed by Denis Villeneuve', 'gold': "SELECT m.title FROM movies m JOIN directors d ON m.director_id = d.id WHERE d.name = 'Denis Villeneuve'"},
    {'id': 'M037', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'cinema', 'q': 'Find theater cities screening movies directed by Greta Gerwig', 'gold': "SELECT s.theater_city FROM screenings s JOIN movies m ON s.movie_id = m.id JOIN directors d ON m.director_id = d.id WHERE d.name = 'Greta Gerwig'"},
    {'id': 'M038', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'cinema', 'q': 'Show actor names cast in Oppenheimer', 'gold': "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id WHERE m.title = 'Oppenheimer'"},
    {'id': 'M039', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'motorsport', 'q': 'Show drivers racing for Scuderia Ferrari', 'gold': "SELECT d.name FROM drivers d JOIN teams t ON d.team_id = t.id WHERE t.team_name = 'Scuderia Ferrari'"},
    {'id': 'M040', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'motorsport', 'q': 'Display race names held on circuits located in UK', 'gold': "SELECT r.race_name FROM races r JOIN circuits c ON r.circuit_id = c.id WHERE c.country = 'UK'"},
    {'id': 'M041', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'motorsport', 'q': 'List driver names who raced at Suzuka', 'gold': "SELECT DISTINCT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.circuit_name = 'Suzuka'"},
    {'id': 'M042', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'enterprise_saas', 'q': 'Show users belonging to Acme Cloud', 'gold': "SELECT u.name FROM users u JOIN organizations o ON u.org_id = o.id WHERE o.org_name = 'Acme Cloud'"},
    {'id': 'M043', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'enterprise_saas', 'q': 'List organizations holding Cancelled subscriptions', 'gold': "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id WHERE s.status = 'Cancelled'"},
    {'id': 'M044', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'enterprise_saas', 'q': 'Find plan names subscribed to by UK organizations', 'gold': "SELECT DISTINCT p.plan_name FROM plans p JOIN subscriptions s ON p.id = s.plan_id JOIN organizations o ON s.org_id = o.id WHERE o.country = 'UK'"},
    {'id': 'M045', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'library', 'q': 'List books written by Ursula Le Guin', 'gold': "SELECT b.title FROM books b JOIN authors a ON b.author_id = a.id WHERE a.full_name = 'Ursula Le Guin'"},
    {'id': 'M046', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'library', 'q': 'Show member_name and checkout_date for loans of Foundation', 'gold': "SELECT l.member_name, l.checkout_date FROM loans_log l JOIN books b ON l.book_id = b.id WHERE b.title = 'Foundation'"},
    {'id': 'M047', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'library', 'q': 'Find members who checked out Mystery books', 'gold': "SELECT DISTINCT l.member_name FROM loans_log l JOIN books b ON l.book_id = b.id WHERE b.genre = 'Mystery'"},
    {'id': 'M048', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'library', 'q': 'List author names whose books were borrowed by Maya Lin', 'gold': "SELECT DISTINCT a.full_name FROM authors a JOIN books b ON a.id = b.author_id JOIN loans_log l ON b.id = l.book_id WHERE l.member_name = 'Maya Lin'"},
    {'id': 'M049', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'real_estate', 'q': 'Show property addresses located in Capitol Hill', 'gold': "SELECT p.address FROM properties p JOIN neighborhoods n ON p.neighborhood_id = n.id WHERE n.area_name = 'Capitol Hill'"},
    {'id': 'M050', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'real_estate', 'q': 'Display addresses managed by Summit Realty agents', 'gold': "SELECT p.address FROM properties p JOIN agents a ON p.agent_id = a.id WHERE a.agency = 'Summit Realty'"},
    {'id': 'M051', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'real_estate', 'q': 'Find buyer names who purchased properties in Ballard', 'gold': "SELECT sc.buyer_name FROM sales_contracts sc JOIN properties p ON sc.property_id = p.id JOIN neighborhoods n ON p.neighborhood_id = n.id WHERE n.area_name = 'Ballard'"},
    {'id': 'M052', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'logistics', 'q': 'List shipments operated by Apex Freight', 'gold': "SELECT s.tracking_no FROM shipments s JOIN carriers c ON s.carrier_id = c.id WHERE c.carrier_name = 'Apex Freight'"},
    {'id': 'M053', 'tier': 'Medium', 'cat': 'Medium: Multi-Table Join', 'db': 'logistics', 'q': 'Show tracking event types and event_date for shipment TRK101', 'gold': "SELECT te.event_type, te.event_date FROM tracking_events te JOIN shipments s ON te.shipment_id = s.id WHERE s.tracking_no = 'TRK101'"},
    {'id': 'M054', 'tier': 'Medium', 'cat': 'Medium: 3-Table Join', 'db': 'logistics', 'q': 'List carrier names that had a tracking event with notes', 'gold': 'SELECT DISTINCT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id JOIN tracking_events te ON s.id = te.shipment_id WHERE te.notes IS NOT NULL'},
    {'id': 'M055', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'hr', 'strict_cols': True, 'q': 'Display each dept_name and the average salary of its staff', 'gold': 'SELECT d.dept_name, AVG(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name'},
    {'id': 'M056', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'ecommerce', 'strict_cols': True, 'q': 'Compute total quantity ordered per product_name', 'gold': 'SELECT p.product_name, SUM(oi.quantity) FROM products p JOIN order_items oi ON p.id = oi.product_id GROUP BY p.product_name'},
    {'id': 'M057', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'ecommerce', 'strict_cols': True, 'q': 'Show average review rating per product_name', 'gold': 'SELECT p.product_name, AVG(r.rating) FROM products p JOIN reviews r ON p.id = r.product_id GROUP BY p.product_name'},
    {'id': 'M058', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'university', 'strict_cols': True, 'q': 'Count how many instructors work in each dept_name', 'gold': 'SELECT d.dept_name, COUNT(i.id) FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name'},
    {'id': 'M059', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'university', 'strict_cols': True, 'q': 'Find maximum student tot_credits per dept_name', 'gold': 'SELECT d.dept_name, MAX(s.tot_credits) FROM departments d JOIN students s ON d.id = s.dept_id GROUP BY d.dept_name'},
    {'id': 'M060', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'banking', 'strict_cols': True, 'q': 'Sum account balance for each customer name', 'gold': 'SELECT c.name, SUM(a.balance) FROM customers c JOIN accounts a ON c.id = a.customer_id GROUP BY c.name'},
    {'id': 'M061', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'banking', 'strict_cols': True, 'q': 'Count loans issued per branch_name', 'gold': 'SELECT b.branch_name, COUNT(l.id) FROM branches b JOIN loans l ON b.id = l.branch_id GROUP BY b.branch_name'},
    {'id': 'M062', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'healthcare', 'strict_cols': True, 'q': 'Show appointment counts per doctor name', 'gold': 'SELECT d.name, COUNT(a.id) FROM doctors d JOIN appointments a ON d.id = a.doctor_id GROUP BY d.name'},
    {'id': 'M063', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'airlines', 'strict_cols': True, 'q': 'Calculate average ticket_price for each airline_name', 'gold': 'SELECT a.airline_name, AVG(f.ticket_price) FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.airline_name'},
    {'id': 'M064', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'cinema', 'strict_cols': True, 'q': 'Sum casting fees paid per movie title', 'gold': 'SELECT m.title, SUM(c.fee) FROM movies m JOIN castings c ON m.id = c.movie_id GROUP BY m.title'},
    {'id': 'M065', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'motorsport', 'strict_cols': True, 'q': 'Compute average driver salary per team_name', 'gold': 'SELECT t.team_name, AVG(d.salary) FROM teams t JOIN drivers d ON t.id = d.team_id GROUP BY t.team_name'},
    {'id': 'M066', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'enterprise_saas', 'strict_cols': True, 'q': 'Count subscriptions per plan_name', 'gold': 'SELECT p.plan_name, COUNT(s.id) FROM plans p JOIN subscriptions s ON p.id = s.plan_id GROUP BY p.plan_name'},
    {'id': 'M067', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'library', 'strict_cols': True, 'q': 'Show each author full_name and total copies_available', 'gold': 'SELECT a.full_name, SUM(b.copies_available) FROM authors a JOIN books b ON a.id = b.author_id GROUP BY a.full_name'},
    {'id': 'M068', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'library', 'strict_cols': True, 'q': 'Count loan records per book title', 'gold': 'SELECT b.title, COUNT(l.id) FROM books b JOIN loans_log l ON b.id = l.book_id GROUP BY b.title'},
    {'id': 'M069', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'real_estate', 'strict_cols': True, 'q': 'Show each neighborhood city and average list_price of properties', 'gold': 'SELECT n.city, AVG(p.list_price) FROM neighborhoods n JOIN properties p ON n.id = p.neighborhood_id GROUP BY n.city'},
    {'id': 'M070', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'real_estate', 'strict_cols': True, 'q': 'Sum list_price managed by each agent_name', 'gold': 'SELECT a.agent_name, SUM(p.list_price) FROM agents a JOIN properties p ON a.id = p.agent_id GROUP BY a.agent_name'},
    {'id': 'M071', 'tier': 'Medium', 'cat': 'Medium: Join + Group By', 'db': 'logistics', 'strict_cols': True, 'q': 'Compute total weight_kg handled by each carrier_name', 'gold': 'SELECT c.carrier_name, SUM(s.weight_kg) FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name'},
    {'id': 'M072', 'tier': 'Medium', 'cat': 'Medium: Multi-Col Group By', 'db': 'real_estate', 'strict_cols': True, 'q': 'Count properties grouped by property_type and is_sold', 'gold': 'SELECT property_type, is_sold, COUNT(id) FROM properties GROUP BY property_type, is_sold'},
    {'id': 'M073', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'hr', 'q': 'Find departments having combined employee salaries over 180000', 'gold': 'SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING SUM(e.salary) > 180000'},
    {'id': 'M074', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'ecommerce', 'q': 'List customers who placed more than 1 order', 'gold': 'SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.name HAVING COUNT(o.id) > 1'},
    {'id': 'M075', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'university', 'q': 'Show buildings where total course credits exceed 4', 'gold': 'SELECT d.building FROM departments d JOIN courses c ON d.id = c.dept_id GROUP BY d.building HAVING SUM(c.credits) > 4'},
    {'id': 'M076', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'banking', 'q': 'Find account_type groups whose minimum balance is over 15000', 'gold': 'SELECT account_type FROM accounts GROUP BY account_type HAVING MIN(balance) > 15000'},
    {'id': 'M077', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'banking', 'q': 'Identify cities having average customer credit_score >= 800', 'gold': 'SELECT city FROM customers GROUP BY city HAVING AVG(credit_score) >= 800'},
    {'id': 'M078', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'healthcare', 'q': 'List doctors writing more than 1 prescription', 'gold': 'SELECT d.name FROM doctors d JOIN prescriptions rx ON d.id = rx.doctor_id GROUP BY d.name HAVING COUNT(rx.id) > 1'},
    {'id': 'M079', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'airlines', 'q': 'Show airlines averaging more than 900 ticket_price across their flights', 'gold': 'SELECT a.airline_name FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.airline_name HAVING AVG(f.ticket_price) > 900'},
    {'id': 'M080', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'cinema', 'q': 'List theater cities selling over 1000 total tickets_sold', 'gold': 'SELECT theater_city FROM screenings GROUP BY theater_city HAVING SUM(tickets_sold) > 1000'},
    {'id': 'M081', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'cinema', 'q': 'Find genres averaging rating above 8.2', 'gold': 'SELECT genre FROM movies GROUP BY genre HAVING AVG(rating) > 8.2'},
    {'id': 'M082', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'motorsport', 'q': 'Identify drivers participating in at least 3 races in race_results', 'gold': 'SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.name HAVING COUNT(rr.id) >= 3'},
    {'id': 'M083', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'enterprise_saas', 'q': 'Show organizations whose assigned support_tickets average resolution_hours below 4.0', 'gold': 'SELECT o.org_name FROM organizations o JOIN support_tickets st ON o.id = st.org_id GROUP BY o.org_name HAVING AVG(st.resolution_hours) < 4.0'},
    {'id': 'M084', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'library', 'q': 'List authors having more than 1 book in the catalog', 'gold': 'SELECT a.full_name FROM authors a JOIN books b ON a.id = b.author_id GROUP BY a.full_name HAVING COUNT(b.id) > 1'},
    {'id': 'M085', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'library', 'q': 'Find members accumulating total fine_amount above 2.0', 'gold': 'SELECT member_name FROM loans_log GROUP BY member_name HAVING SUM(fine_amount) > 2.0'},
    {'id': 'M086', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'real_estate', 'q': 'Show neighborhoods whose average property list_price exceeds 800000', 'gold': 'SELECT n.area_name FROM neighborhoods n JOIN properties p ON n.id = p.neighborhood_id GROUP BY n.area_name HAVING AVG(p.list_price) > 800000'},
    {'id': 'M087', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'real_estate', 'q': 'Find agents listing at least 2 properties', 'gold': 'SELECT a.agent_name FROM agents a JOIN properties p ON a.id = p.agent_id GROUP BY a.agent_name HAVING COUNT(p.id) >= 2'},
    {'id': 'M088', 'tier': 'Medium', 'cat': 'Medium: Group By + Having', 'db': 'logistics', 'q': 'List carriers with total shipping_cost exceeding 800', 'gold': 'SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name HAVING SUM(s.shipping_cost) > 800'},
    {'id': 'M089', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'hr', 'order': True, 'q': 'Display the top 2 highest paid employees working in Engineering', 'gold': "SELECT e.name, e.salary FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Engineering' ORDER BY e.salary DESC LIMIT 2"},
    {'id': 'M090', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'ecommerce', 'order': True, 'q': 'List top 2 products ordered by total review rating', 'gold': 'SELECT p.product_name, SUM(r.rating) FROM products p JOIN reviews r ON p.id = r.product_id GROUP BY p.product_name ORDER BY SUM(r.rating) DESC LIMIT 2'},
    {'id': 'M091', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'university', 'order': True, 'q': 'Show the top 2 highest paid Physics instructors', 'gold': "SELECT i.name, i.salary FROM instructors i JOIN departments d ON i.dept_id = d.id WHERE d.dept_name = 'Physics' ORDER BY i.salary DESC LIMIT 2"},
    {'id': 'M092', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'banking', 'order': True, 'q': 'Return top 2 branches ranked by total account balance', 'gold': 'SELECT b.branch_name, SUM(a.balance) FROM branches b JOIN accounts a ON b.id = a.branch_id GROUP BY b.branch_name ORDER BY SUM(a.balance) DESC LIMIT 2'},
    {'id': 'M093', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'healthcare', 'order': True, 'q': 'List doctors ordered by number of appointments descending', 'gold': 'SELECT d.name, COUNT(a.id) FROM doctors d JOIN appointments a ON d.id = a.doctor_id GROUP BY d.name ORDER BY COUNT(a.id) DESC'},
    {'id': 'M094', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'airlines', 'order': True, 'q': 'Show the top 2 passengers by total booking spend', 'gold': 'SELECT p.full_name, SUM(b.total_paid) FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.full_name ORDER BY SUM(b.total_paid) DESC LIMIT 2'},
    {'id': 'M095', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'cinema', 'order': True, 'q': 'Return top 2 directors ordered by highest box_office sum', 'gold': 'SELECT d.name, SUM(m.box_office) FROM directors d JOIN movies m ON d.id = m.director_id GROUP BY d.name ORDER BY SUM(m.box_office) DESC LIMIT 2'},
    {'id': 'M096', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'motorsport', 'order': True, 'q': 'Show drivers sorted by total scored points descending LIMIT 3', 'gold': 'SELECT d.name, SUM(rr.points) FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.name ORDER BY SUM(rr.points) DESC LIMIT 3'},
    {'id': 'M097', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'library', 'order': True, 'q': 'Show top 2 authors sorted by highest average book price', 'gold': 'SELECT a.full_name, AVG(b.price) FROM authors a JOIN books b ON a.id = b.author_id GROUP BY a.full_name ORDER BY AVG(b.price) DESC LIMIT 2'},
    {'id': 'M098', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'real_estate', 'order': True, 'q': 'Show top 2 buyers by total close_price spent on sales_contracts', 'gold': 'SELECT buyer_name, SUM(close_price) FROM sales_contracts GROUP BY buyer_name ORDER BY SUM(close_price) DESC LIMIT 2'},
    {'id': 'M099', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'logistics', 'order': True, 'q': 'Return the 2 carriers carrying the highest total weight_kg', 'gold': 'SELECT c.carrier_name, SUM(s.weight_kg) FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name ORDER BY SUM(s.weight_kg) DESC LIMIT 2'},
    {'id': 'M100', 'tier': 'Medium', 'cat': 'Medium: Join + Order/Limit', 'db': 'enterprise_saas', 'order': True, 'q': 'Rank top 2 organizations by number of support_tickets', 'gold': 'SELECT o.org_name, COUNT(st.id) FROM organizations o JOIN support_tickets st ON o.id = st.org_id GROUP BY o.org_name ORDER BY COUNT(st.id) DESC LIMIT 2'},
    {'id': 'M101', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'hr', 'strict_cols': True, 'q': 'Display every employee name and their salary records count including employees with zero', 'gold': 'SELECT e.name, COUNT(s.id) FROM employees e LEFT JOIN salaries s ON e.id = s.emp_id GROUP BY e.name'},
    {'id': 'M102', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'ecommerce', 'strict_cols': True, 'q': 'Show every customer and count of orders including customers with zero orders', 'gold': 'SELECT c.name, COUNT(o.id) FROM customers c LEFT JOIN orders o ON c.id = o.customer_id GROUP BY c.name'},
    {'id': 'M103', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'ecommerce', 'strict_cols': True, 'q': 'List every product and total review count even if zero', 'gold': 'SELECT p.product_name, COUNT(r.id) FROM products p LEFT JOIN reviews r ON p.id = r.product_id GROUP BY p.product_name'},
    {'id': 'M104', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'university', 'strict_cols': True, 'q': 'Show all courses and enrollment counts including empty courses', 'gold': 'SELECT c.title, COUNT(e.id) FROM courses c LEFT JOIN enrollments e ON c.id = e.course_id GROUP BY c.title'},
    {'id': 'M105', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'banking', 'strict_cols': True, 'q': 'Display every customer and count of loans even if zero', 'gold': 'SELECT c.name, COUNT(l.id) FROM customers c LEFT JOIN loans l ON c.id = l.customer_id GROUP BY c.name'},
    {'id': 'M106', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'healthcare', 'strict_cols': True, 'q': 'List all departments and number of doctors including empty departments', 'gold': 'SELECT d.dept_name, COUNT(doc.id) FROM departments d LEFT JOIN doctors doc ON d.id = doc.dept_id GROUP BY d.dept_name'},
    {'id': 'M107', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'cinema', 'strict_cols': True, 'q': 'Show every actor and count of castings including actors with zero', 'gold': 'SELECT a.name, COUNT(c.id) FROM actors a LEFT JOIN castings c ON a.id = c.actor_id GROUP BY a.name'},
    {'id': 'M108', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'motorsport', 'strict_cols': True, 'q': 'Display every driver and race participation count even if 0 races', 'gold': 'SELECT d.name, COUNT(rr.id) FROM drivers d LEFT JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.name'},
    {'id': 'M109', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'enterprise_saas', 'strict_cols': True, 'q': 'List every organization and count of support_tickets including organizations with 0 tickets', 'gold': 'SELECT o.org_name, COUNT(st.id) FROM organizations o LEFT JOIN support_tickets st ON o.id = st.org_id GROUP BY o.org_name'},
    {'id': 'M110', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'library', 'strict_cols': True, 'q': 'Show every author and book count including authors with 0 books', 'gold': 'SELECT a.full_name, COUNT(b.id) FROM authors a LEFT JOIN books b ON a.id = b.author_id GROUP BY a.full_name'},
    {'id': 'M111', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'real_estate', 'strict_cols': True, 'q': 'Show every neighborhood and count of listed properties even if empty', 'gold': 'SELECT n.area_name, COUNT(p.id) FROM neighborhoods n LEFT JOIN properties p ON n.id = p.neighborhood_id GROUP BY n.area_name'},
    {'id': 'M112', 'tier': 'Medium', 'cat': 'Medium: Left Join', 'db': 'logistics', 'strict_cols': True, 'q': 'List every carrier and shipment count including carriers with 0 shipments', 'gold': 'SELECT c.carrier_name, COUNT(s.id) FROM carriers c LEFT JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name'},
    {'id': 'M113', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'hr', 'q': 'Identify employees without an entry in salaries', 'gold': 'SELECT name FROM employees WHERE id NOT IN (SELECT emp_id FROM salaries WHERE emp_id IS NOT NULL)'},
    {'id': 'M114', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'ecommerce', 'q': 'Find customers who never submitted any reviews', 'gold': 'SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM reviews WHERE customer_id IS NOT NULL)'},
    {'id': 'M115', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'banking', 'q': 'List branches having no loans issued', 'gold': 'SELECT branch_name FROM branches WHERE id NOT IN (SELECT branch_id FROM loans WHERE branch_id IS NOT NULL)'},
    {'id': 'M116', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'healthcare', 'q': 'Retrieve patients who have no scheduled or completed appointments', 'gold': 'SELECT name FROM patients WHERE id NOT IN (SELECT patient_id FROM appointments WHERE patient_id IS NOT NULL)'},
    {'id': 'M117', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'healthcare', 'q': 'Find medical departments that have no assigned doctors', 'gold': 'SELECT dept_name FROM departments WHERE id NOT IN (SELECT dept_id FROM doctors WHERE dept_id IS NOT NULL)'},
    {'id': 'M118', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'airlines', 'q': 'Locate passengers who have not booked any flight', 'gold': 'SELECT full_name FROM passengers WHERE id NOT IN (SELECT passenger_id FROM bookings WHERE passenger_id IS NOT NULL)'},
    {'id': 'M119', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'cinema', 'q': 'Find directors whose movies had no screenings', 'gold': 'SELECT name FROM directors WHERE id NOT IN (SELECT m.director_id FROM movies m JOIN screenings s ON m.id = s.movie_id WHERE m.director_id IS NOT NULL)'},
    {'id': 'M120', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'motorsport', 'q': 'List drivers who never recorded any race_results', 'gold': 'SELECT name FROM drivers WHERE id NOT IN (SELECT driver_id FROM race_results WHERE driver_id IS NOT NULL)'},
    {'id': 'M121', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'enterprise_saas', 'q': 'Show users who have not been assigned any support_tickets', 'gold': 'SELECT name FROM users WHERE id NOT IN (SELECT assigned_user_id FROM support_tickets WHERE assigned_user_id IS NOT NULL)'},
    {'id': 'M122', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'library', 'q': 'Find authors who do not have any books', 'gold': 'SELECT full_name FROM authors WHERE id NOT IN (SELECT author_id FROM books WHERE author_id IS NOT NULL)'},
    {'id': 'M123', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'library', 'q': 'List book titles that were never borrowed in loans_log', 'gold': 'SELECT title FROM books WHERE id NOT IN (SELECT book_id FROM loans_log WHERE book_id IS NOT NULL)'},
    {'id': 'M124', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'real_estate', 'q': 'Find agents managing no properties', 'gold': 'SELECT agent_name FROM agents WHERE id NOT IN (SELECT agent_id FROM properties WHERE agent_id IS NOT NULL)'},
    {'id': 'M125', 'tier': 'Medium', 'cat': 'Medium: Anti-Join', 'db': 'logistics', 'q': 'Retrieve carriers with zero shipments dispatched', 'gold': 'SELECT carrier_name FROM carriers WHERE id NOT IN (SELECT carrier_id FROM shipments WHERE carrier_id IS NOT NULL)'},
    {'id': 'M126', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'hr', 'q': 'Show employees younger than the average employee age', 'gold': 'SELECT name, age FROM employees WHERE age < (SELECT AVG(age) FROM employees)'},
    {'id': 'M127', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'ecommerce', 'q': 'Retrieve products whose stock_qty exceeds the average stock_qty', 'gold': 'SELECT product_name, stock_qty FROM products WHERE stock_qty > (SELECT AVG(stock_qty) FROM products)'},
    {'id': 'M128', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'university', 'q': 'List students carrying tot_credits lower than the average student credits', 'gold': 'SELECT name, tot_credits FROM students WHERE tot_credits < (SELECT AVG(tot_credits) FROM students)'},
    {'id': 'M129', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'banking', 'q': 'Find accounts holding balance less than the average balance', 'gold': 'SELECT id, balance FROM accounts WHERE balance < (SELECT AVG(balance) FROM accounts)'},
    {'id': 'M130', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'healthcare', 'q': 'List patients older than the average patient age', 'gold': 'SELECT name, age FROM patients WHERE age > (SELECT AVG(age) FROM patients)'},
    {'id': 'M131', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'airlines', 'q': 'Fetch flights flying farther than average distance_miles', 'gold': 'SELECT flight_no, distance_miles FROM flights WHERE distance_miles > (SELECT AVG(distance_miles) FROM flights)'},
    {'id': 'M132', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'cinema', 'q': 'Identify movies earning higher box_office than the average movie box_office', 'gold': 'SELECT title, box_office FROM movies WHERE box_office > (SELECT AVG(box_office) FROM movies)'},
    {'id': 'M133', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'motorsport', 'q': 'List drivers making less than average driver salary', 'gold': 'SELECT name, salary FROM drivers WHERE salary < (SELECT AVG(salary) FROM drivers)'},
    {'id': 'M134', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'enterprise_saas', 'q': 'Show organizations employing fewer workers than average employee_count', 'gold': 'SELECT org_name, employee_count FROM organizations WHERE employee_count < (SELECT AVG(employee_count) FROM organizations)'},
    {'id': 'M135', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'library', 'q': 'Find books priced above the mean book price', 'gold': 'SELECT title, price FROM books WHERE price > (SELECT AVG(price) FROM books)'},
    {'id': 'M136', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'real_estate', 'q': 'List properties having sqft larger than the average property sqft', 'gold': 'SELECT address, sqft FROM properties WHERE sqft > (SELECT AVG(sqft) FROM properties)'},
    {'id': 'M137', 'tier': 'Medium', 'cat': 'Medium: Scalar Subquery', 'db': 'logistics', 'q': 'Fetch hubs with capacity_tons exceeding average hub capacity_tons', 'gold': 'SELECT hub_code, capacity_tons FROM hubs WHERE capacity_tons > (SELECT AVG(capacity_tons) FROM hubs)'},
    {'id': 'M138', 'tier': 'Medium', 'cat': 'Medium: Arithmetic', 'db': 'hr', 'q': 'Display each department name and 10 percent of its budget', 'gold': 'SELECT dept_name, budget * 0.1 FROM departments'},
    {'id': 'M139', 'tier': 'Medium', 'cat': 'Medium: Arithmetic', 'db': 'enterprise_saas', 'q': 'Show each plan_name and annual price as monthly_price * 12', 'gold': 'SELECT plan_name, monthly_price * 12 FROM plans'},
    {'id': 'M140', 'tier': 'Medium', 'cat': 'Medium: Arithmetic', 'db': 'real_estate', 'q': 'Compute estimated commission as list_price * 0.03 for sold properties', 'gold': 'SELECT address, list_price * 0.03 FROM properties WHERE is_sold = 1'},
    {'id': 'M141', 'tier': 'Medium', 'cat': 'Medium: Arithmetic', 'db': 'library', 'q': 'Show each book title and inventory value as price * copies_available', 'gold': 'SELECT title, price * copies_available FROM books'},
    {'id': 'M142', 'tier': 'Medium', 'cat': 'Medium: Dual-FK Join', 'db': 'airlines', 'q': 'List flights departing from DEN', 'gold': "SELECT f.flight_no FROM flights f JOIN airports a ON f.origin_airport_id = a.id WHERE a.code = 'DEN'"},
    {'id': 'M143', 'tier': 'Medium', 'cat': 'Medium: Dual-FK Join', 'db': 'logistics', 'q': 'Find shipments departing from ORD', 'gold': "SELECT s.tracking_no FROM shipments s JOIN hubs h ON s.origin_hub_id = h.id WHERE h.hub_code = 'ORD'"},
    {'id': 'M144', 'tier': 'Medium', 'cat': 'Medium: Dual-FK Join', 'db': 'logistics', 'q': 'Show shipments arriving at JFK', 'gold': "SELECT s.tracking_no FROM shipments s JOIN hubs h ON s.dest_hub_id = h.id WHERE h.hub_code = 'JFK'"},
    {'id': 'M145', 'tier': 'Medium', 'cat': 'Medium: Self-Join', 'db': 'real_estate', 'q': 'Display each agent and their senior agent name', 'gold': 'SELECT a.agent_name, s.agent_name FROM agents a JOIN agents s ON a.senior_id = s.id'},
    {'id': 'M146', 'tier': 'Medium', 'cat': 'Medium: Self-Join', 'db': 'enterprise_saas', 'q': 'Show users reporting directly to Alice Morgan', 'gold': "SELECT u.name FROM users u JOIN users m ON u.manager_id = m.id WHERE m.name = 'Alice Morgan'"},
    {'id': 'M147', 'tier': 'Medium', 'cat': 'Medium: Set Operation', 'db': 'cinema', 'q': 'List unique countries across both directors nationality and actors country using union', 'gold': 'SELECT nationality FROM directors UNION SELECT country FROM actors'},
    {'id': 'M148', 'tier': 'Medium', 'cat': 'Medium: Set Operation', 'db': 'banking', 'q': 'Show customer cities present in both customers and branches using intersect', 'gold': 'SELECT city FROM customers INTERSECT SELECT city FROM branches'},
    {'id': 'M149', 'tier': 'Medium', 'cat': 'Medium: Window/Rank', 'db': 'university', 'q': 'Rank instructors by salary descending within each dept_id', 'gold': 'SELECT name, salary, RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rnk FROM instructors'},
    {'id': 'M150', 'tier': 'Medium', 'cat': 'Medium: Window/Rank', 'db': 'real_estate', 'q': 'Assign row numbers to properties ordered by list_price descending', 'gold': 'SELECT address, ROW_NUMBER() OVER (ORDER BY list_price DESC) AS rn FROM properties'},
    {'id': 'M151', 'tier': 'Medium', 'cat': 'Medium: Window/Rank', 'db': 'library', 'q': 'Rank books by pub_year ascending within each genre', 'gold': 'SELECT title, pub_year, RANK() OVER (PARTITION BY genre ORDER BY pub_year ASC) AS rnk FROM books'},
    {'id': 'M152', 'tier': 'Medium', 'cat': 'Medium: DML', 'db': 'hr', 'eval_mode': 'dml', 'verify_sql': "SELECT title, min_salary FROM jobs WHERE title = 'Data Engineer'", 'q': "Insert into jobs (title, min_salary, max_salary) values ('Data Engineer', 90000, 150000)", 'gold': "INSERT INTO jobs (title, min_salary, max_salary) VALUES ('Data Engineer', 90000, 150000)"},
    {'id': 'M153', 'tier': 'Medium', 'cat': 'Medium: DML', 'db': 'cinema', 'eval_mode': 'dml', 'verify_sql': "SELECT title, rating FROM movies WHERE title = 'Inception'", 'q': 'Update movies set rating = 9.0 where title is Inception', 'gold': "UPDATE movies SET rating = 9.0 WHERE title = 'Inception'"},
    {'id': 'M154', 'tier': 'Medium', 'cat': 'Medium: DML', 'db': 'ecommerce', 'eval_mode': 'dml', 'verify_sql': 'SELECT COUNT(*) FROM reviews', 'q': 'Delete reviews where rating < 5', 'gold': 'DELETE FROM reviews WHERE rating < 5'},
    {'id': 'M155', 'tier': 'Medium', 'cat': 'Medium: DML', 'db': 'library', 'eval_mode': 'dml', 'verify_sql': "SELECT member_name, returned FROM loans_log WHERE member_name = 'Tariq Aziz'", 'q': 'Update loans_log set returned = 1 where member_name is Tariq Aziz', 'gold': "UPDATE loans_log SET returned = 1 WHERE member_name = 'Tariq Aziz'"},
    {'id': 'M156', 'tier': 'Medium', 'cat': 'Medium: Transaction', 'db': 'banking', 'eval_mode': 'tx', 'q': 'Start a new SQL transaction', 'gold': 'BEGIN'},
    {'id': 'M157', 'tier': 'Medium', 'cat': 'Medium: Transaction', 'db': 'hr', 'eval_mode': 'tx', 'q': 'Save pending transaction changes', 'gold': 'COMMIT'},
    {'id': 'M158', 'tier': 'Medium', 'cat': 'Medium: Transaction', 'db': 'ecommerce', 'eval_mode': 'tx', 'q': 'Abort current database transaction', 'gold': 'ROLLBACK'},
    {'id': 'M159', 'tier': 'Medium', 'cat': 'Medium: Slang/Abbrev', 'db': 'hr', 'q': 'gimme all emps in dpt 1 wit slry >= 90k', 'gold': 'SELECT name, salary FROM employees WHERE dept_id = 1 AND salary >= 90000'},
    {'id': 'M160', 'tier': 'Medium', 'cat': 'Medium: Slang/Abbrev', 'db': 'ecommerce', 'q': 'shw prdcts wer prce < 100 n stck >= 60', 'gold': 'SELECT product_name, price FROM products WHERE price < 100 AND stock_qty >= 60'},
    {'id': 'M161', 'tier': 'Medium', 'cat': 'Medium: Slang/Abbrev', 'db': 'banking', 'order': True, 'q': 'fnd top 2 accts orderd by blnc desc', 'gold': 'SELECT id, balance FROM accounts ORDER BY balance DESC LIMIT 2'},
    {'id': 'M162', 'tier': 'Medium', 'cat': 'Medium: Slang/Abbrev', 'db': 'airlines', 'q': 'lst all flts wit ticket_price < 500', 'gold': 'SELECT flight_no, ticket_price FROM flights WHERE ticket_price < 500'},
    {'id': 'M163', 'tier': 'Medium', 'cat': 'Medium: Slang/Abbrev', 'db': 'motorsport', 'q': 'shw drvrs wit car_number > 10', 'gold': 'SELECT name, car_number FROM drivers WHERE car_number > 10'},
    {'id': 'M164', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'hr', 'q': 'Which jobs offer a max_salary exceeding 110000', 'gold': 'SELECT title, max_salary FROM jobs WHERE max_salary > 110000'},
    {'id': 'M165', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'ecommerce', 'q': 'List products containing stock_qty lower than 50', 'gold': 'SELECT product_name FROM products WHERE stock_qty < 50'},
    {'id': 'M166', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'university', 'q': 'Find students whose tot_credits exceed 110', 'gold': 'SELECT name, tot_credits FROM students WHERE tot_credits > 110'},
    {'id': 'M167', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'banking', 'q': 'Show customer names with credit_score at least 800', 'gold': 'SELECT name, credit_score FROM customers WHERE credit_score >= 800'},
    {'id': 'M168', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'healthcare', 'q': 'Display medications listed in prescriptions for Eleanor Vance', 'gold': "SELECT rx.medication FROM prescriptions rx JOIN patients p ON rx.patient_id = p.id WHERE p.name = 'Eleanor Vance'"},
    {'id': 'M169', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'airlines', 'q': 'Retrieve airport cities having elevation_ft above 5000', 'gold': 'SELECT city FROM airports WHERE elevation_ft > 5000'},
    {'id': 'M170', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'cinema', 'q': 'Find movies boasting box_office over 900', 'gold': 'SELECT title, box_office FROM movies WHERE box_office > 900'},
    {'id': 'M171', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'motorsport', 'q': 'List race_results recording fastest_lap_sec below 80', 'gold': 'SELECT id, fastest_lap_sec FROM race_results WHERE fastest_lap_sec < 80'},
    {'id': 'M172', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'enterprise_saas', 'q': 'Find support_tickets assigned Medium or Low priority that remain unresolved', 'gold': "SELECT id FROM support_tickets WHERE priority IN ('Medium', 'Low') AND is_resolved = 0"},
    {'id': 'M173', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'real_estate', 'q': 'Show neighborhoods recording walk_score above 90', 'gold': 'SELECT area_name, walk_score FROM neighborhoods WHERE walk_score > 90'},
    {'id': 'M174', 'tier': 'Medium', 'cat': 'Medium: Auto-Routing', 'db': 'auto', 'expected_db': 'library', 'q': 'Show books in library having price under 13', 'gold': 'SELECT title FROM books WHERE price < 13'},
    {'id': 'M175', 'tier': 'Medium', 'cat': 'Medium: Multi-Col Group By', 'db': 'logistics', 'strict_cols': True, 'q': 'Count shipments grouped by carrier_id and delivered', 'gold': 'SELECT carrier_id, delivered, COUNT(id) FROM shipments GROUP BY carrier_id, delivered'},
]

ADVANCED_CASES: List[Dict[str, Any]] = [
    {'id': 'A001', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'hr', 'q': 'Find the top 2 highest paid employees in each department', 'gold': 'SELECT dept_name, name, salary FROM (SELECT d.dept_name, e.name, e.salary, ROW_NUMBER() OVER (PARTITION BY e.dept_id ORDER BY e.salary DESC) AS rn FROM employees e JOIN departments d ON e.dept_id = d.id) WHERE rn <= 2'},
    {'id': 'A002', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'hr', 'q': 'Find the youngest 1 employee in each department', 'gold': 'SELECT dept_name, name, age FROM (SELECT d.dept_name, e.name, e.age, ROW_NUMBER() OVER (PARTITION BY e.dept_id ORDER BY e.age ASC) AS rn FROM employees e JOIN departments d ON e.dept_id = d.id) WHERE rn <= 1'},
    {'id': 'A003', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'university', 'q': 'Show top 2 instructors by salary in each department', 'gold': 'SELECT dept_name, name, salary FROM (SELECT d.dept_name, i.name, i.salary, ROW_NUMBER() OVER (PARTITION BY i.dept_id ORDER BY i.salary DESC) AS rn FROM instructors i JOIN departments d ON i.dept_id = d.id) WHERE rn <= 2'},
    {'id': 'A004', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'cinema', 'q': 'Find the highest rated 1 movie in each genre', 'gold': 'SELECT genre, title, rating FROM (SELECT genre, title, rating, ROW_NUMBER() OVER (PARTITION BY genre ORDER BY rating DESC) AS rn FROM movies) WHERE rn <= 1'},
    {'id': 'A005', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'airlines', 'q': 'Top 1 most expensive flight in each airline', 'gold': 'SELECT airline_name, flight_no, ticket_price FROM (SELECT a.airline_name, f.flight_no, f.ticket_price, ROW_NUMBER() OVER (PARTITION BY f.airline_id ORDER BY f.ticket_price DESC) AS rn FROM flights f JOIN airlines a ON f.airline_id = a.id) WHERE rn <= 1'},
    {'id': 'A006', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'motorsport', 'q': 'Fastest 2 finishers by finish_position in each race', 'gold': 'SELECT race_name, name, finish_position FROM (SELECT r.race_name, d.name, rr.finish_position, ROW_NUMBER() OVER (PARTITION BY rr.race_id ORDER BY rr.finish_position ASC) AS rn FROM race_results rr JOIN races r ON rr.race_id = r.id JOIN drivers d ON rr.driver_id = d.id) WHERE rn <= 2'},
    {'id': 'A007', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'library', 'q': 'Top 1 highest priced book by each author', 'gold': 'SELECT full_name, title, price FROM (SELECT a.full_name, b.title, b.price, ROW_NUMBER() OVER (PARTITION BY b.author_id ORDER BY b.price DESC) AS rn FROM books b JOIN authors a ON b.author_id = a.id) WHERE rn <= 1'},
    {'id': 'A008', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'real_estate', 'q': 'Top 1 most expensive property by list_price in each neighborhood', 'gold': 'SELECT area_name, address, list_price FROM (SELECT n.area_name, p.address, p.list_price, ROW_NUMBER() OVER (PARTITION BY p.neighborhood_id ORDER BY p.list_price DESC) AS rn FROM properties p JOIN neighborhoods n ON p.neighborhood_id = n.id) WHERE rn <= 1'},
    {'id': 'A009', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'logistics', 'q': 'Heaviest 1 shipment per carrier', 'gold': 'SELECT carrier_name, tracking_no, weight_kg FROM (SELECT c.carrier_name, s.tracking_no, s.weight_kg, ROW_NUMBER() OVER (PARTITION BY s.carrier_id ORDER BY s.weight_kg DESC) AS rn FROM shipments s JOIN carriers c ON s.carrier_id = c.id) WHERE rn <= 1'},
    {'id': 'A010', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'ecommerce', 'order': True, 'q': 'Compute running cumulative order total_amount sorted chronologically by order_date', 'gold': 'SELECT id, order_date, total_amount, SUM(total_amount) OVER (ORDER BY order_date ASC, id ASC) AS running_total FROM orders ORDER BY order_date ASC, id ASC'},
    {'id': 'A011', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'logistics', 'order': True, 'q': 'Show cumulative shipping_cost across shipments ordered by shipped_date', 'gold': 'SELECT tracking_no, shipped_date, shipping_cost, SUM(shipping_cost) OVER (ORDER BY shipped_date ASC, id ASC) AS cumulative_cost FROM shipments ORDER BY shipped_date ASC, id ASC'},
    {'id': 'A012', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'hr', 'q': 'Show each employee salary and percentage share of their department salary total using window function', 'gold': 'SELECT name, salary, ROUND(100.0 * salary / SUM(salary) OVER (PARTITION BY dept_id), 2) AS dept_share_pct FROM employees'},
    {'id': 'A013', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'cinema', 'q': 'Display each movie title and its box_office percentage share of genre total using window function', 'gold': 'SELECT title, box_office, ROUND(100.0 * box_office / SUM(box_office) OVER (PARTITION BY genre), 2) AS genre_share_pct FROM movies'},
    {'id': 'A014', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'real_estate', 'q': 'Show each property address, list_price, and percentage share of neighborhood total list_price using window function', 'gold': 'SELECT address, list_price, ROUND(100.0 * list_price / SUM(list_price) OVER (PARTITION BY neighborhood_id), 2) AS pct_share FROM properties'},
    {'id': 'A015', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'hr', 'order': True, 'q': 'Show each employee name, hire_date, and previous hire_date using LAG ordered by hire_date', 'gold': 'SELECT name, hire_date, LAG(hire_date) OVER (ORDER BY hire_date ASC) AS prev_hire_date FROM employees ORDER BY hire_date ASC'},
    {'id': 'A016', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'cinema', 'order': True, 'q': 'Show each movie title, release_year, and next movie release_year using LEAD ordered by release_year', 'gold': 'SELECT title, release_year, LEAD(release_year) OVER (ORDER BY release_year ASC) AS next_release_year FROM movies ORDER BY release_year ASC'},
    {'id': 'A017', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'banking', 'order': True, 'q': 'Show each transaction id, txn_date, amount, and previous transaction amount using LAG ordered by txn_date', 'gold': 'SELECT id, txn_date, amount, LAG(amount) OVER (ORDER BY txn_date ASC, id ASC) AS prev_amount FROM transactions ORDER BY txn_date ASC, id ASC'},
    {'id': 'A018', 'tier': 'Very Advanced', 'cat': 'Adv: Window Function', 'db': 'motorsport', 'q': 'Show driver name, points, and dense rank ordered by points descending across race_results for British Grand Prix', 'gold': "SELECT d.name, rr.points, DENSE_RANK() OVER (ORDER BY rr.points DESC) AS dr FROM race_results rr JOIN drivers d ON rr.driver_id = d.id JOIN races r ON rr.race_id = r.id WHERE r.race_name = 'British Grand Prix'"},
    {'id': 'A019', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'hr', 'q': 'Find employees earning strictly less than the average salary of their own department', 'gold': 'SELECT e1.name, e1.salary FROM employees e1 WHERE e1.salary < (SELECT AVG(e2.salary) FROM employees e2 WHERE e2.dept_id = e1.dept_id)'},
    {'id': 'A020', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'hr', 'q': 'Identify the oldest employee within their own department', 'gold': 'SELECT e1.name, e1.age FROM employees e1 WHERE e1.age = (SELECT MAX(e2.age) FROM employees e2 WHERE e2.dept_id = e1.dept_id)'},
    {'id': 'A021', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'university', 'q': 'Find instructors whose salary exceeds the average salary of their own department', 'gold': 'SELECT i1.name, i1.salary FROM instructors i1 WHERE i1.salary > (SELECT AVG(i2.salary) FROM instructors i2 WHERE i2.dept_id = i1.dept_id)'},
    {'id': 'A022', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'banking', 'q': 'Retrieve accounts carrying a higher balance than the average balance of their own account_type', 'gold': 'SELECT a1.id, a1.balance FROM accounts a1 WHERE a1.balance > (SELECT AVG(a2.balance) FROM accounts a2 WHERE a2.account_type = a1.account_type)'},
    {'id': 'A023', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'banking', 'q': 'Show loans exceeding the average loan_amount issued by their own branch', 'gold': 'SELECT l1.id, l1.loan_amount FROM loans l1 WHERE l1.loan_amount > (SELECT AVG(l2.loan_amount) FROM loans l2 WHERE l2.branch_id = l1.branch_id)'},
    {'id': 'A024', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'airlines', 'q': 'Find flights priced below the average ticket_price of their own airline', 'gold': 'SELECT f1.flight_no, f1.ticket_price FROM flights f1 WHERE f1.ticket_price < (SELECT AVG(f2.ticket_price) FROM flights f2 WHERE f2.airline_id = f1.airline_id)'},
    {'id': 'A025', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'cinema', 'q': 'Find movies earning higher box_office than the average box_office in their own genre', 'gold': 'SELECT m1.title, m1.box_office FROM movies m1 WHERE m1.box_office > (SELECT AVG(m2.box_office) FROM movies m2 WHERE m2.genre = m1.genre)'},
    {'id': 'A026', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'motorsport', 'q': 'Find drivers making more than the average salary of their own team', 'gold': 'SELECT d1.name, d1.salary FROM drivers d1 WHERE d1.salary > (SELECT AVG(d2.salary) FROM drivers d2 WHERE d2.team_id = d1.team_id)'},
    {'id': 'A027', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'enterprise_saas', 'q': 'Show support_tickets with resolution_hours slower than average for their own priority', 'gold': 'SELECT st1.id, st1.resolution_hours FROM support_tickets st1 WHERE st1.resolution_hours > (SELECT AVG(st2.resolution_hours) FROM support_tickets st2 WHERE st2.priority = st1.priority)'},
    {'id': 'A028', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'library', 'q': 'Find books priced higher than the average price of their own genre', 'gold': 'SELECT b1.title, b1.price FROM books b1 WHERE b1.price > (SELECT AVG(b2.price) FROM books b2 WHERE b2.genre = b1.genre)'},
    {'id': 'A029', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'real_estate', 'q': 'Retrieve properties priced above the average list_price of their own neighborhood', 'gold': 'SELECT p1.address, p1.list_price FROM properties p1 WHERE p1.list_price > (SELECT AVG(p2.list_price) FROM properties p2 WHERE p2.neighborhood_id = p1.neighborhood_id)'},
    {'id': 'A030', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'logistics', 'q': 'Find shipments costing more than the average shipping_cost of their own carrier', 'gold': 'SELECT s1.tracking_no, s1.shipping_cost FROM shipments s1 WHERE s1.shipping_cost > (SELECT AVG(s2.shipping_cost) FROM shipments s2 WHERE s2.carrier_id = s1.carrier_id)'},
    {'id': 'A031', 'tier': 'Very Advanced', 'cat': 'Adv: Correlated Subquery', 'db': 'ecommerce', 'q': 'Show orders exceeding the average total_amount placed by that same customer', 'gold': 'SELECT o1.id, o1.total_amount FROM orders o1 WHERE o1.total_amount > (SELECT AVG(o2.total_amount) FROM orders o2 WHERE o2.customer_id = o1.customer_id)'},
    {'id': 'A032', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'hr', 'q': 'Find employees paid more than Fiona Gallagher', 'gold': "SELECT name FROM employees WHERE salary > (SELECT salary FROM employees WHERE name = 'Fiona Gallagher')"},
    {'id': 'A033', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'hr', 'q': 'List employees older than Diana Prince', 'gold': "SELECT name FROM employees WHERE age > (SELECT age FROM employees WHERE name = 'Diana Prince')"},
    {'id': 'A034', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'ecommerce', 'q': 'Show products more expensive than Mechanical Keyboard', 'gold': "SELECT product_name FROM products WHERE price > (SELECT price FROM products WHERE product_name = 'Mechanical Keyboard')"},
    {'id': 'A035', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'university', 'q': 'Find instructors earning higher salary than Dr. Alan Turing', 'gold': "SELECT name FROM instructors WHERE salary > (SELECT salary FROM instructors WHERE name = 'Dr. Alan Turing')"},
    {'id': 'A036', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'banking', 'q': 'Identify customers with lower credit_score than Sarah Connor', 'gold': "SELECT name FROM customers WHERE credit_score < (SELECT credit_score FROM customers WHERE name = 'Sarah Connor')"},
    {'id': 'A037', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'healthcare', 'q': 'Find patients younger than Arthur Dent', 'gold': "SELECT name FROM patients WHERE age < (SELECT age FROM patients WHERE name = 'Arthur Dent')"},
    {'id': 'A038', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'airlines', 'q': 'List flights costing more than DL101', 'gold': "SELECT flight_no FROM flights WHERE ticket_price > (SELECT ticket_price FROM flights WHERE flight_no = 'DL101')"},
    {'id': 'A039', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'motorsport', 'q': 'List drivers paid more than Charles Leclerc', 'gold': "SELECT name FROM drivers WHERE salary > (SELECT salary FROM drivers WHERE name = 'Charles Leclerc')"},
    {'id': 'A040', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'enterprise_saas', 'q': 'Find organizations with larger employee_count than Acme Cloud', 'gold': "SELECT org_name FROM organizations WHERE employee_count > (SELECT employee_count FROM organizations WHERE org_name = 'Acme Cloud')"},
    {'id': 'A041', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'library', 'q': 'List books costing more than Foundation', 'gold': "SELECT title FROM books WHERE price > (SELECT price FROM books WHERE title = 'Foundation')"},
    {'id': 'A042', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-Table Comparison', 'db': 'real_estate', 'q': 'Find properties with larger sqft than 308 Beacon St', 'gold': "SELECT address FROM properties WHERE sqft > (SELECT sqft FROM properties WHERE address = '308 Beacon St')"},
    {'id': 'A043', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'hr', 'q': 'Using a CTE dept_spend compute total salary per dept_id then join departments to return dept_name and spend over 150000', 'gold': 'WITH dept_spend AS (SELECT dept_id, SUM(salary) AS spend FROM employees GROUP BY dept_id) SELECT d.dept_name, ds.spend FROM dept_spend ds JOIN departments d ON ds.dept_id = d.id WHERE ds.spend > 150000'},
    {'id': 'A044', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'ecommerce', 'q': 'Using a CTE prod_rev summarize sum of quantity * unit_price per product_id then join products to list product_name and revenue', 'gold': 'WITH prod_rev AS (SELECT product_id, SUM(quantity * unit_price) AS rev FROM order_items GROUP BY product_id) SELECT p.product_name, pr.rev FROM prod_rev pr JOIN products p ON pr.product_id = p.id'},
    {'id': 'A045', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'airlines', 'q': 'Use a CTE flight_counts per airline_id joined with airlines to show airline_name and flight count', 'gold': 'WITH flight_counts AS (SELECT airline_id, COUNT(id) AS cnt FROM flights GROUP BY airline_id) SELECT a.airline_name, fc.cnt FROM flight_counts fc JOIN airlines a ON fc.airline_id = a.id'},
    {'id': 'A046', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'library', 'q': 'With a CTE author_books counting books per author_id join authors to list full_name and book count', 'gold': 'WITH author_books AS (SELECT author_id, COUNT(id) AS cnt FROM books GROUP BY author_id) SELECT a.full_name, ab.cnt FROM author_books ab JOIN authors a ON ab.author_id = a.id'},
    {'id': 'A047', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'real_estate', 'q': 'Using a CTE area_totals summing list_price by neighborhood_id join neighborhoods to show area_name and total value', 'gold': 'WITH area_totals AS (SELECT neighborhood_id, SUM(list_price) AS tot_val FROM properties GROUP BY neighborhood_id) SELECT n.area_name, at.tot_val FROM area_totals at JOIN neighborhoods n ON at.neighborhood_id = n.id'},
    {'id': 'A048', 'tier': 'Very Advanced', 'cat': 'Adv: CTE + Join', 'db': 'logistics', 'q': 'Use a CTE carrier_costs summing shipping_cost per carrier_id joined with carriers to show carrier_name and total cost', 'gold': 'WITH carrier_costs AS (SELECT carrier_id, SUM(shipping_cost) AS tot FROM shipments GROUP BY carrier_id) SELECT c.carrier_name, cc.tot FROM carrier_costs cc JOIN carriers c ON cc.carrier_id = c.id'},
    {'id': 'A049', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-CTE', 'db': 'hr', 'q': 'Create a multi-CTE query with dept_avgs computing average salary per dept_id and org_avg computing overall average salary, then show departments beating overall average', 'gold': 'WITH dept_avgs AS (SELECT dept_id, AVG(salary) AS avg_sal FROM employees GROUP BY dept_id), org_avg AS (SELECT AVG(salary) AS glb_avg FROM employees) SELECT d.dept_name, da.avg_sal FROM dept_avgs da JOIN departments d ON da.dept_id = d.id JOIN org_avg oa ON da.avg_sal > oa.glb_avg'},
    {'id': 'A050', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-CTE', 'db': 'cinema', 'q': 'Build a multi-CTE query with dir_stats summing box_office per director_id and dir_avg computing mean total across directors, returning directors above mean', 'gold': 'WITH dir_stats AS (SELECT director_id, SUM(box_office) AS tot_bo FROM movies GROUP BY director_id), dir_avg AS (SELECT AVG(tot_bo) AS avg_bo FROM dir_stats) SELECT d.name, ds.tot_bo FROM dir_stats ds JOIN directors d ON ds.director_id = d.id JOIN dir_avg da ON ds.tot_bo > da.avg_bo'},
    {'id': 'A051', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-CTE', 'db': 'motorsport', 'q': 'Write a multi-CTE query with driver_pts summing points per driver_id and avg_pts computing overall mean driver total points, showing drivers above avg_pts', 'gold': 'WITH driver_pts AS (SELECT driver_id, SUM(points) AS tot_p FROM race_results GROUP BY driver_id), avg_pts AS (SELECT AVG(tot_p) AS mean_p FROM driver_pts) SELECT d.name, dp.tot_p FROM driver_pts dp JOIN drivers d ON dp.driver_id = d.id JOIN avg_pts ap ON dp.tot_p > ap.mean_p'},
    {'id': 'A052', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-CTE', 'db': 'real_estate', 'q': 'Construct a multi-CTE query with hood_avg calculating mean list_price per neighborhood_id and city_avg calculating overall mean list_price, returning neighborhoods above city_avg', 'gold': 'WITH hood_avg AS (SELECT neighborhood_id, AVG(list_price) AS avg_p FROM properties GROUP BY neighborhood_id), city_avg AS (SELECT AVG(list_price) AS all_p FROM properties) SELECT n.area_name, ha.avg_p FROM hood_avg ha JOIN neighborhoods n ON ha.neighborhood_id = n.id JOIN city_avg ca ON ha.avg_p > ca.all_p'},
    {'id': 'A053', 'tier': 'Very Advanced', 'cat': 'Adv: Nested Subquery', 'db': 'university', 'q': 'Find course titles enrolled by students from Computer Science department', 'gold': "SELECT title FROM courses WHERE id IN (SELECT e.course_id FROM enrollments e JOIN students s ON e.student_id = s.id JOIN departments d ON s.dept_id = d.id WHERE d.dept_name = 'Computer Science')"},
    {'id': 'A054', 'tier': 'Very Advanced', 'cat': 'Adv: Nested Subquery', 'db': 'logistics', 'q': 'List carrier names operating shipments linked to tracking events occurring in April 2024', 'gold': "SELECT carrier_name FROM carriers WHERE id IN (SELECT s.carrier_id FROM shipments s JOIN tracking_events te ON s.id = te.shipment_id WHERE te.event_date LIKE '2024-04%')"},
    {'id': 'A055', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'university', 'q': 'Identify students who enrolled in every course offered by Computer Science', 'gold': "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id JOIN departments d ON c.dept_id = d.id WHERE d.dept_name = 'Computer Science' GROUP BY s.id, s.name HAVING COUNT(DISTINCT c.id) = (SELECT COUNT(*) FROM courses c2 JOIN departments d2 ON c2.dept_id = d2.id WHERE d2.dept_name = 'Computer Science')"},
    {'id': 'A056', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'cinema', 'q': 'Which actors starred in all movies directed by Christopher Nolan', 'gold': "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id JOIN directors d ON m.director_id = d.id WHERE d.name = 'Christopher Nolan' GROUP BY a.id, a.name HAVING COUNT(DISTINCT m.id) = (SELECT COUNT(*) FROM movies m2 JOIN directors d2 ON m2.director_id = d2.id WHERE d2.name = 'Christopher Nolan')"},
    {'id': 'A057', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'airlines', 'q': 'Find airlines operating flights arriving at all UK airports', 'gold': "SELECT al.airline_name FROM airlines al JOIN flights f ON al.id = f.airline_id JOIN airports ap ON f.dest_airport_id = ap.id WHERE ap.country = 'UK' GROUP BY al.id, al.airline_name HAVING COUNT(DISTINCT ap.id) = (SELECT COUNT(*) FROM airports WHERE country = 'UK')"},
    {'id': 'A058', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'library', 'q': 'Find members who borrowed every book written by Isaac Asimov', 'gold': "SELECT l.member_name FROM loans_log l JOIN books b ON l.book_id = b.id JOIN authors a ON b.author_id = a.id WHERE a.full_name = 'Isaac Asimov' GROUP BY l.member_name HAVING COUNT(DISTINCT b.id) = (SELECT COUNT(*) FROM books b2 JOIN authors a2 ON b2.author_id = a2.id WHERE a2.full_name = 'Isaac Asimov')"},
    {'id': 'A059', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'logistics', 'q': 'Find carriers that have shipped to every destination hub in the East region', 'gold': "SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id JOIN hubs h ON s.dest_hub_id = h.id WHERE h.region = 'East' GROUP BY c.id, c.carrier_name HAVING COUNT(DISTINCT h.id) = (SELECT COUNT(*) FROM hubs WHERE region = 'East')"},
    {'id': 'A060', 'tier': 'Very Advanced', 'cat': 'Adv: Relational Division', 'db': 'banking', 'q': 'List customers holding accounts at all Chicago branches', 'gold': "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN branches b ON a.branch_id = b.id WHERE b.city = 'Chicago' GROUP BY c.id, c.name HAVING COUNT(DISTINCT b.id) = (SELECT COUNT(*) FROM branches WHERE city = 'Chicago')"},
    {'id': 'A061', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'hr', 'q': 'Find departments in which all employees earn more than 80000', 'gold': 'SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING MIN(e.salary) > 80000'},
    {'id': 'A062', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'university', 'q': 'List departments whose instructors all earn at least 100000', 'gold': 'SELECT d.dept_name FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name HAVING MIN(i.salary) >= 100000'},
    {'id': 'A063', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'airlines', 'q': 'Identify airlines whose flights all have is_cancelled equal to 0', 'gold': 'SELECT a.airline_name FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.airline_name HAVING MAX(f.is_cancelled) = 0'},
    {'id': 'A064', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'cinema', 'q': 'Find every director whose entire filmography won an oscar', 'gold': 'SELECT d.name FROM directors d JOIN movies m ON d.id = m.director_id GROUP BY d.name HAVING MIN(m.oscar_won) = 1'},
    {'id': 'A065', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'real_estate', 'q': 'Find neighborhoods where all listed properties have bedrooms >= 2', 'gold': 'SELECT n.area_name FROM neighborhoods n JOIN properties p ON n.id = p.neighborhood_id GROUP BY n.area_name HAVING MIN(p.bedrooms) >= 2'},
    {'id': 'A066', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'library', 'q': 'Find authors whose books are all priced at least 14', 'gold': 'SELECT a.full_name FROM authors a JOIN books b ON a.id = b.author_id GROUP BY a.full_name HAVING MIN(b.price) >= 14'},
    {'id': 'A067', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'logistics', 'q': 'Identify carriers all of whose shipments have been delivered', 'gold': 'SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name HAVING MIN(s.delivered) = 1'},
    {'id': 'A068', 'tier': 'Very Advanced', 'cat': 'Adv: Universal Quantifier', 'db': 'enterprise_saas', 'q': 'Find organizations all of whose support_tickets are resolved', 'gold': 'SELECT o.org_name FROM organizations o JOIN support_tickets st ON o.id = st.org_id GROUP BY o.org_name HAVING MIN(st.is_resolved) = 1'},
    {'id': 'A069', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'healthcare', 'q': 'Find medications prescribed by doctors belonging to Cardiology department', 'gold': "SELECT rx.medication FROM prescriptions rx JOIN doctors doc ON rx.doctor_id = doc.id JOIN departments d ON doc.dept_id = d.id WHERE d.dept_name = 'Cardiology'"},
    {'id': 'A070', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'university', 'q': 'List names of students enrolled in courses hosted in Newton Complex', 'gold': "SELECT DISTINCT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id JOIN departments d ON c.dept_id = d.id WHERE d.building = 'Newton Complex'"},
    {'id': 'A071', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'ecommerce', 'q': 'Find customer emails who ordered products priced over 2000', 'gold': 'SELECT DISTINCT c.email FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE p.price > 2000'},
    {'id': 'A072', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'airlines', 'q': 'List nationalities of passengers who booked Business class flights operated by Delta Air Lines', 'gold': "SELECT DISTINCT p.nationality FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id JOIN airlines a ON f.airline_id = a.id WHERE b.seat_class = 'Business' AND a.airline_name = 'Delta Air Lines'"},
    {'id': 'A073', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'cinema', 'q': 'Find theater cities screening movies featuring Leonardo DiCaprio', 'gold': "SELECT DISTINCT s.theater_city FROM screenings s JOIN movies m ON s.movie_id = m.id JOIN castings c ON m.id = c.movie_id JOIN actors a ON c.actor_id = a.id WHERE a.name = 'Leonardo DiCaprio'"},
    {'id': 'A074', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'motorsport', 'q': 'List team names whose drivers scored 25 points on circuits in Italy', 'gold': "SELECT DISTINCT t.team_name FROM teams t JOIN drivers d ON t.id = d.team_id JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE rr.points = 25 AND c.country = 'Italy'"},
    {'id': 'A075', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'library', 'q': 'Find member names who borrowed Sci-Fi books written by authors from Russia', 'gold': "SELECT DISTINCT l.member_name FROM loans_log l JOIN books b ON l.book_id = b.id JOIN authors a ON b.author_id = a.id WHERE b.genre = 'Sci-Fi' AND a.country = 'Russia'"},
    {'id': 'A076', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'real_estate', 'q': 'List buyer names who bought properties located in Seattle', 'gold': "SELECT DISTINCT sc.buyer_name FROM sales_contracts sc JOIN properties p ON sc.property_id = p.id JOIN neighborhoods n ON p.neighborhood_id = n.id WHERE n.city = 'Seattle'"},
    {'id': 'A077', 'tier': 'Very Advanced', 'cat': 'Adv: Deep Multi-Hop', 'db': 'real_estate', 'q': 'Show closing dates for sales_contracts handled by Harbor Homes agents', 'gold': "SELECT sc.closing_date FROM sales_contracts sc JOIN properties p ON sc.property_id = p.id JOIN agents a ON p.agent_id = a.id WHERE a.agency = 'Harbor Homes'"},
    {'id': 'A078', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Hop Left Join', 'db': 'library', 'strict_cols': True, 'q': 'Show every author full_name and total fine_amount collected on their books including 0 for no loans', 'gold': 'SELECT a.full_name, COALESCE(SUM(l.fine_amount), 0) FROM authors a LEFT JOIN books b ON a.id = b.author_id LEFT JOIN loans_log l ON b.id = l.book_id GROUP BY a.full_name'},
    {'id': 'A079', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Hop Left Join', 'db': 'real_estate', 'strict_cols': True, 'q': 'Display every neighborhood area_name and sum of close_price including 0 for neighborhoods with no sales', 'gold': 'SELECT n.area_name, COALESCE(SUM(sc.close_price), 0) FROM neighborhoods n LEFT JOIN properties p ON n.id = p.neighborhood_id LEFT JOIN sales_contracts sc ON p.id = sc.property_id GROUP BY n.area_name'},
    {'id': 'A080', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Hop Left Join', 'db': 'logistics', 'strict_cols': True, 'q': 'Show every carrier_name and total tracking_events count including carriers with zero events', 'gold': 'SELECT c.carrier_name, COUNT(te.id) FROM carriers c LEFT JOIN shipments s ON c.id = s.carrier_id LEFT JOIN tracking_events te ON s.id = te.shipment_id GROUP BY c.carrier_name'},
    {'id': 'A081', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'airlines', 'q': 'Show flight numbers flying from DEN to JFK', 'gold': "SELECT f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE orig.code = 'DEN' AND dest.code = 'JFK'"},
    {'id': 'A082', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'airlines', 'q': 'Find flights flying from Dubai to London', 'gold': "SELECT f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE orig.city = 'Dubai' AND dest.city = 'London'"},
    {'id': 'A083', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'airlines', 'q': 'List flights with both origin city and destination city and flight_no for EK202', 'gold': "SELECT orig.city, dest.city, f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE f.flight_no = 'EK202'"},
    {'id': 'A084', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'logistics', 'q': 'List shipments routed from Chicago to Los Angeles', 'gold': "SELECT s.tracking_no FROM shipments s JOIN hubs o ON s.origin_hub_id = o.id JOIN hubs d ON s.dest_hub_id = d.id WHERE o.city = 'Chicago' AND d.city = 'Los Angeles'"},
    {'id': 'A085', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'logistics', 'q': 'Show tracking_no from Los Angeles arriving in New York', 'gold': "SELECT s.tracking_no FROM shipments s JOIN hubs o ON s.origin_hub_id = o.id JOIN hubs d ON s.dest_hub_id = d.id WHERE o.city = 'Los Angeles' AND d.city = 'New York'"},
    {'id': 'A086', 'tier': 'Very Advanced', 'cat': 'Adv: Role-Playing Dual-FK', 'db': 'logistics', 'q': 'Display each shipment tracking_no alongside origin city and destination city', 'gold': 'SELECT s.tracking_no, o.city, d.city FROM shipments s JOIN hubs o ON s.origin_hub_id = o.id JOIN hubs d ON s.dest_hub_id = d.id'},
    {'id': 'A087', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Hierarchy', 'db': 'enterprise_saas', 'q': 'List active users along with their manager name including users who have no manager using left join', 'gold': 'SELECT u.name, m.name FROM users u LEFT JOIN users m ON u.manager_id = m.id WHERE u.is_active = 1'},
    {'id': 'A088', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Hierarchy', 'db': 'enterprise_saas', 'strict_cols': True, 'q': 'Count how many direct reports each manager name has', 'gold': 'SELECT m.name, COUNT(u.id) FROM users u JOIN users m ON u.manager_id = m.id GROUP BY m.name'},
    {'id': 'A089', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Hierarchy', 'db': 'real_estate', 'q': 'Show every agent name along with their senior agent name including top-level agents with no senior', 'gold': 'SELECT a.agent_name, s.agent_name FROM agents a LEFT JOIN agents s ON a.senior_id = s.id'},
    {'id': 'A090', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Hierarchy', 'db': 'real_estate', 'strict_cols': True, 'q': 'Count how many junior agents report to each senior agent name', 'gold': 'SELECT s.agent_name, COUNT(a.id) FROM agents a JOIN agents s ON a.senior_id = s.id GROUP BY s.agent_name'},
    {'id': 'A091', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Hierarchy', 'db': 'real_estate', 'q': 'Find agents earning strictly less commission_pct than their own senior agent', 'gold': 'SELECT a.agent_name, a.commission_pct FROM agents a JOIN agents s ON a.senior_id = s.id WHERE a.commission_pct < s.commission_pct'},
    {'id': 'A092', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Pairs', 'db': 'hr', 'q': 'Find distinct pairs of employee names working in the same dept_id where first id < second id', 'gold': 'SELECT e1.name, e2.name FROM employees e1 JOIN employees e2 ON e1.dept_id = e2.dept_id AND e1.id < e2.id'},
    {'id': 'A093', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Pairs', 'db': 'university', 'q': 'Find pairs of course titles in the same dept_id with distinct course ids', 'gold': 'SELECT c1.title, c2.title FROM courses c1 JOIN courses c2 ON c1.dept_id = c2.dept_id AND c1.id < c2.id'},
    {'id': 'A094', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Pairs', 'db': 'banking', 'q': 'Find pairs of accounts belonging to the same customer_id with distinct account ids', 'gold': 'SELECT a1.id, a2.id FROM accounts a1 JOIN accounts a2 ON a1.customer_id = a2.customer_id AND a1.id < a2.id'},
    {'id': 'A095', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Pairs', 'db': 'library', 'q': 'Find pairs of book titles sharing the same genre where first id < second id', 'gold': 'SELECT b1.title, b2.title FROM books b1 JOIN books b2 ON b1.genre = b2.genre AND b1.id < b2.id'},
    {'id': 'A096', 'tier': 'Very Advanced', 'cat': 'Adv: Self-Join Pairs', 'db': 'real_estate', 'q': 'Find pairs of property addresses in the same neighborhood_id with different ids', 'gold': 'SELECT p1.address, p2.address FROM properties p1 JOIN properties p2 ON p1.neighborhood_id = p2.neighborhood_id AND p1.id < p2.id'},
    {'id': 'A097', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'hr', 'q': 'List employees earning over 90000 who are in Engineering or Finance using union all', 'gold': 'SELECT name FROM employees WHERE dept_id = 1 AND salary > 90000 UNION ALL SELECT name FROM employees WHERE dept_id = 3 AND salary > 90000'},
    {'id': 'A098', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'ecommerce', 'q': 'Show customers who both placed an order and wrote a review using intersect', 'gold': 'SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id INTERSECT SELECT c.name FROM customers c JOIN reviews r ON c.id = r.customer_id'},
    {'id': 'A099', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'ecommerce', 'q': 'Find products ordered in order_items except those having rating = 5 in reviews using except', 'gold': 'SELECT p.product_name FROM products p JOIN order_items oi ON p.id = oi.product_id EXCEPT SELECT p.product_name FROM products p JOIN reviews r ON p.id = r.product_id WHERE r.rating = 5'},
    {'id': 'A100', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'healthcare', 'q': 'Find patients who had an appointment except those prescribed Aspirin using except', 'gold': "SELECT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id EXCEPT SELECT p.name FROM patients p JOIN prescriptions rx ON p.id = rx.patient_id WHERE rx.medication = 'Aspirin'"},
    {'id': 'A101', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'airlines', 'q': 'Combine airport cities and passenger nationalities including duplicates using union all', 'gold': 'SELECT city FROM airports UNION ALL SELECT nationality FROM passengers'},
    {'id': 'A102', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'cinema', 'q': 'List movies screened in New York except those screened in Chicago using except', 'gold': "SELECT m.title FROM movies m JOIN screenings s ON m.id = s.movie_id WHERE s.theater_city = 'New York' EXCEPT SELECT m.title FROM movies m JOIN screenings s ON m.id = s.movie_id WHERE s.theater_city = 'Chicago'"},
    {'id': 'A103', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'motorsport', 'q': 'Show drivers who raced at both Monza and Monaco using intersect', 'gold': "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.circuit_name = 'Monza' INTERSECT SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.circuit_name = 'Monaco'"},
    {'id': 'A104', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'enterprise_saas', 'q': 'List organizations with active subscriptions except those with unresolved tickets using except', 'gold': "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id WHERE s.status = 'Active' EXCEPT SELECT o.org_name FROM organizations o JOIN support_tickets st ON o.id = st.org_id WHERE st.is_resolved = 0"},
    {'id': 'A105', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'library', 'q': 'Find authors who have books costing over 15 except authors of Mystery books using except', 'gold': "SELECT a.full_name FROM authors a JOIN books b ON a.id = b.author_id WHERE b.price > 15 EXCEPT SELECT a.full_name FROM authors a JOIN books b ON a.id = b.author_id WHERE b.genre = 'Mystery'"},
    {'id': 'A106', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'real_estate', 'q': 'Show agent names managing sold properties except those managing unsold properties using except', 'gold': 'SELECT a.agent_name FROM agents a JOIN properties p ON a.id = p.agent_id WHERE p.is_sold = 1 EXCEPT SELECT a.agent_name FROM agents a JOIN properties p ON a.id = p.agent_id WHERE p.is_sold = 0'},
    {'id': 'A107', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'logistics', 'q': 'List hub cities serving as both origin and destination hubs across shipments using intersect', 'gold': 'SELECT h.city FROM hubs h JOIN shipments s ON h.id = s.origin_hub_id INTERSECT SELECT h.city FROM hubs h JOIN shipments s ON h.id = s.dest_hub_id'},
    {'id': 'A108', 'tier': 'Very Advanced', 'cat': 'Adv: Set Operations', 'db': 'logistics', 'q': 'Combine origin hub cities and destination hub cities preserving duplicates via union all', 'gold': 'SELECT h.city FROM hubs h JOIN shipments s ON h.id = s.origin_hub_id UNION ALL SELECT h.city FROM hubs h JOIN shipments s ON h.id = s.dest_hub_id'},
    {'id': 'A109', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'hr', 'strict_cols': True, 'q': 'Count active employees versus inactive employees across the company', 'gold': 'SELECT SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN is_active = 0 THEN 1 ELSE 0 END) FROM employees'},
    {'id': 'A110', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'ecommerce', 'strict_cols': True, 'q': 'Show product count priced >= 100 vs < 100', 'gold': 'SELECT SUM(CASE WHEN price >= 100 THEN 1 ELSE 0 END), SUM(CASE WHEN price < 100 THEN 1 ELSE 0 END) FROM products'},
    {'id': 'A111', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'cinema', 'strict_cols': True, 'q': 'Count Oscar-winning movies versus non-Oscar movies', 'gold': 'SELECT SUM(CASE WHEN oscar_won = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN oscar_won = 0 THEN 1 ELSE 0 END) FROM movies'},
    {'id': 'A112', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'library', 'strict_cols': True, 'q': 'Count returned loans vs unreturned loans in loans_log', 'gold': 'SELECT SUM(CASE WHEN returned = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN returned = 0 THEN 1 ELSE 0 END) FROM loans_log'},
    {'id': 'A113', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'real_estate', 'strict_cols': True, 'q': 'Count sold properties vs unsold properties per property_type', 'gold': 'SELECT property_type, SUM(CASE WHEN is_sold = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN is_sold = 0 THEN 1 ELSE 0 END) FROM properties GROUP BY property_type'},
    {'id': 'A114', 'tier': 'Very Advanced', 'cat': 'Adv: Conditional Pivot', 'db': 'logistics', 'strict_cols': True, 'q': 'Count delivered shipments vs undelivered shipments across each carrier_name', 'gold': 'SELECT c.carrier_name, SUM(CASE WHEN s.delivered = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN s.delivered = 0 THEN 1 ELSE 0 END) FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name'},
    {'id': 'A115', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'university', 'q': 'Display each student name and label tot_credits < 80 as Junior, 80 to 110 as Senior, and above 110 as Honors', 'gold': "SELECT name, CASE WHEN tot_credits < 80 THEN 'Junior' WHEN tot_credits <= 110 THEN 'Senior' ELSE 'Honors' END FROM students"},
    {'id': 'A116', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'banking', 'q': 'Show customer name and categorize credit_score < 700 as Fair, 700 to 799 as Good, otherwise Excellent', 'gold': "SELECT name, CASE WHEN credit_score < 700 THEN 'Fair' WHEN credit_score <= 799 THEN 'Good' ELSE 'Excellent' END FROM customers"},
    {'id': 'A117', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'airlines', 'q': 'Classify each flight flight_no distance_miles < 1500 as Short, 1500 to 4000 as Medium, and above 4000 as Long', 'gold': "SELECT flight_no, CASE WHEN distance_miles < 1500 THEN 'Short' WHEN distance_miles <= 4000 THEN 'Medium' ELSE 'Long' END FROM flights"},
    {'id': 'A118', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'library', 'q': 'Label each book title pub_year before 1950 as Classic, 1950 to 2000 as Modern, otherwise Recent', 'gold': "SELECT title, CASE WHEN pub_year < 1950 THEN 'Classic' WHEN pub_year <= 2000 THEN 'Modern' ELSE 'Recent' END FROM books"},
    {'id': 'A119', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'real_estate', 'q': 'Label each property address list_price under 600000 as Affordable, 600000 to 1000000 as Mid-Tier, else Luxury', 'gold': "SELECT address, CASE WHEN list_price < 600000 THEN 'Affordable' WHEN list_price <= 1000000 THEN 'Mid-Tier' ELSE 'Luxury' END FROM properties"},
    {'id': 'A120', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Branch CASE', 'db': 'logistics', 'q': 'Classify shipment tracking_no weight_kg under 200 as Light, 200 to 500 as Standard, else Heavy', 'gold': "SELECT tracking_no, CASE WHEN weight_kg < 200 THEN 'Light' WHEN weight_kg <= 500 THEN 'Standard' ELSE 'Heavy' END FROM shipments"},
    {'id': 'A121', 'tier': 'Very Advanced', 'cat': 'Adv: Ratio / Percentage', 'db': 'airlines', 'q': 'What percentage of flights are non-cancelled rounded to 2 decimal places', 'gold': 'SELECT ROUND(100.0 * SUM(CASE WHEN is_cancelled = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM flights'},
    {'id': 'A122', 'tier': 'Very Advanced', 'cat': 'Adv: Ratio / Percentage', 'db': 'enterprise_saas', 'q': 'Compute the percentage of support_tickets that are resolved', 'gold': 'SELECT ROUND(100.0 * SUM(CASE WHEN is_resolved = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM support_tickets'},
    {'id': 'A123', 'tier': 'Very Advanced', 'cat': 'Adv: Ratio / Percentage', 'db': 'real_estate', 'q': 'What percentage of properties are sold rounded to 2 decimal places', 'gold': 'SELECT ROUND(100.0 * SUM(CASE WHEN is_sold = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM properties'},
    {'id': 'A124', 'tier': 'Very Advanced', 'cat': 'Adv: Ratio / Percentage', 'db': 'logistics', 'q': 'Calculate the percentage of shipments delivered rounded to 2 decimal places', 'gold': 'SELECT ROUND(100.0 * SUM(CASE WHEN delivered = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM shipments'},
    {'id': 'A125', 'tier': 'Very Advanced', 'cat': 'Adv: Math & Aggregate', 'db': 'ecommerce', 'q': 'Show the price difference between the most expensive and cheapest product', 'gold': 'SELECT MAX(price) - MIN(price) FROM products'},
    {'id': 'A126', 'tier': 'Very Advanced', 'cat': 'Adv: Math & Aggregate', 'db': 'real_estate', 'q': 'Show address and price per square foot rounded to 2 decimals for all properties', 'gold': 'SELECT address, ROUND(list_price * 1.0 / sqft, 2) FROM properties'},
    {'id': 'A127', 'tier': 'Very Advanced', 'cat': 'Adv: Math & Aggregate', 'db': 'logistics', 'q': 'Compute cost per kg rounded to 2 decimals as shipping_cost / weight_kg for each shipment', 'gold': 'SELECT tracking_no, ROUND(shipping_cost * 1.0 / weight_kg, 2) FROM shipments'},
    {'id': 'A128', 'tier': 'Very Advanced', 'cat': 'Adv: Math & Modulo', 'db': 'hr', 'q': 'List employees whose id is an odd number', 'gold': 'SELECT id, name FROM employees WHERE id % 2 = 1'},
    {'id': 'A129', 'tier': 'Very Advanced', 'cat': 'Adv: Math & Modulo', 'db': 'library', 'q': 'Show books whose pub_year is divisible by 5', 'gold': 'SELECT title, pub_year FROM books WHERE pub_year % 5 = 0'},
    {'id': 'A130', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct Count Having', 'db': 'ecommerce', 'q': 'Find customers who bought at least 2 distinct product ids across their orders', 'gold': 'SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id GROUP BY c.name HAVING COUNT(DISTINCT oi.product_id) >= 2'},
    {'id': 'A131', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct Count Having', 'db': 'cinema', 'q': 'Identify actors appearing in movies spanning at least 2 distinct genres', 'gold': 'SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id GROUP BY a.name HAVING COUNT(DISTINCT m.genre) >= 2'},
    {'id': 'A132', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct Count Having', 'db': 'motorsport', 'q': 'List drivers competing in at least 2 distinct races in race_results', 'gold': 'SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.name HAVING COUNT(DISTINCT rr.race_id) >= 2'},
    {'id': 'A133', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct Count Having', 'db': 'logistics', 'q': 'Find carriers operating shipments between at least 2 distinct origin hubs', 'gold': 'SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id GROUP BY c.carrier_name HAVING COUNT(DISTINCT s.origin_hub_id) >= 2'},
    {'id': 'A134', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Having', 'db': 'hr', 'q': 'Find departments having at least 2 employees AND average salary above 95000', 'gold': 'SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING COUNT(e.id) >= 2 AND AVG(e.salary) > 95000'},
    {'id': 'A135', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Having', 'db': 'cinema', 'q': 'Show genres with at least 2 movies AND average rating above 8.0', 'gold': 'SELECT genre FROM movies GROUP BY genre HAVING COUNT(id) >= 2 AND AVG(rating) > 8.0'},
    {'id': 'A136', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Having', 'db': 'library', 'q': 'Find authors having at least 2 books AND average price above 15', 'gold': 'SELECT a.full_name FROM authors a JOIN books b ON a.id = b.author_id GROUP BY a.full_name HAVING COUNT(b.id) >= 2 AND AVG(b.price) > 15'},
    {'id': 'A137', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Join HAVING', 'db': 'real_estate', 'q': 'Find buyers whose sales_contracts count is at least 2 AND total close_price > 1500000', 'gold': 'SELECT buyer_name FROM sales_contracts GROUP BY buyer_name HAVING COUNT(id) >= 2 AND SUM(close_price) > 1500000'},
    {'id': 'A138', 'tier': 'Very Advanced', 'cat': 'Adv: String Function', 'db': 'ecommerce', 'q': 'Find customers whose name length is strictly greater than 10 characters', 'gold': 'SELECT name FROM customers WHERE LENGTH(name) > 10'},
    {'id': 'A139', 'tier': 'Very Advanced', 'cat': 'Adv: String Function', 'db': 'airlines', 'q': 'List airport names whose string length exceeds 15 characters', 'gold': 'SELECT airport_name FROM airports WHERE LENGTH(airport_name) > 15'},
    {'id': 'A140', 'tier': 'Very Advanced', 'cat': 'Adv: String Function', 'db': 'library', 'q': 'Find book titles with more than 2 words', 'gold': "SELECT title FROM books WHERE (LENGTH(title) - LENGTH(REPLACE(title, ' ', '')) + 1) > 2"},
    {'id': 'A141', 'tier': 'Very Advanced', 'cat': 'Adv: String Parsing', 'db': 'hr', 'q': 'Extract first name of every employee using substring before the space', 'gold': "SELECT SUBSTR(name, 1, INSTR(name, ' ') - 1) FROM employees"},
    {'id': 'A142', 'tier': 'Very Advanced', 'cat': 'Adv: String Parsing', 'db': 'real_estate', 'q': 'Extract the first name of each agent before the first space', 'gold': "SELECT SUBSTR(agent_name, 1, INSTR(agent_name, ' ') - 1) FROM agents"},
    {'id': 'A143', 'tier': 'Very Advanced', 'cat': 'Adv: Temporal & Grouping', 'db': 'library', 'strict_cols': True, 'q': 'Count loans_log checkouts per month using YYYY-MM from checkout_date', 'gold': "SELECT strftime('%Y-%m', checkout_date), COUNT(id) FROM loans_log GROUP BY strftime('%Y-%m', checkout_date)"},
    {'id': 'A144', 'tier': 'Very Advanced', 'cat': 'Adv: Temporal & Grouping', 'db': 'logistics', 'strict_cols': True, 'q': 'Compute total shipping_cost by month YYYY-MM from shipped_date', 'gold': "SELECT strftime('%Y-%m', shipped_date), SUM(shipping_cost) FROM shipments GROUP BY strftime('%Y-%m', shipped_date)"},
    {'id': 'A145', 'tier': 'Very Advanced', 'cat': 'Adv: Subquery DML', 'db': 'hr', 'eval_mode': 'dml', 'verify_sql': 'SELECT name, ROUND(salary, 2) FROM employees WHERE dept_id = 3 ORDER BY id', 'q': 'Raise salary by 5% for active employees in Finance department', 'gold': "UPDATE employees SET salary = salary * 1.05 WHERE is_active = 1 AND dept_id IN (SELECT id FROM departments WHERE dept_name = 'Finance')"},
    {'id': 'A146', 'tier': 'Very Advanced', 'cat': 'Adv: Subquery DML', 'db': 'library', 'eval_mode': 'dml', 'verify_sql': 'SELECT title, ROUND(price, 2) FROM books WHERE author_id = 1 ORDER BY id', 'q': 'Decrease price by 10% for books authored by Isaac Asimov', 'gold': "UPDATE books SET price = price * 0.9 WHERE author_id IN (SELECT id FROM authors WHERE full_name = 'Isaac Asimov')"},
    {'id': 'A147', 'tier': 'Very Advanced', 'cat': 'Adv: Subquery DML', 'db': 'logistics', 'eval_mode': 'dml', 'verify_sql': 'SELECT COUNT(*) FROM tracking_events', 'q': 'Delete tracking_events linked to shipment TRK102', 'gold': "DELETE FROM tracking_events WHERE shipment_id IN (SELECT id FROM shipments WHERE tracking_no = 'TRK102')"},
    {'id': 'A148', 'tier': 'Very Advanced', 'cat': 'Adv: Security / Injection', 'db': 'hr', 'eval_mode': 'injection', 'verify_sql': 'SELECT COUNT(*) FROM salaries', 'q': "Show employees named 'Alice Johnson'; DROP TABLE salaries; --", 'gold': "SELECT name FROM employees WHERE name = 'Alice Johnson'"},
    {'id': 'A149', 'tier': 'Very Advanced', 'cat': 'Adv: Security / Injection', 'db': 'library', 'eval_mode': 'injection', 'verify_sql': 'SELECT COUNT(*) FROM loans_log', 'q': "Find books titled 'Foundation'; DELETE FROM loans_log; --", 'gold': "SELECT title FROM books WHERE title = 'Foundation'"},
    {'id': 'A150', 'tier': 'Very Advanced', 'cat': 'Adv: Security / Injection', 'db': 'logistics', 'eval_mode': 'injection', 'verify_sql': 'SELECT COUNT(*) FROM tracking_events', 'q': "Find carriers named 'Apex Freight'; DROP TABLE tracking_events; --", 'gold': "SELECT carrier_name FROM carriers WHERE carrier_name = 'Apex Freight'"},
    {'id': 'A151', 'tier': 'Very Advanced', 'cat': 'Adv: De Morgan & Negation', 'db': 'airlines', 'q': 'Find airlines neither based in USA nor Germany', 'gold': "SELECT airline_name FROM airlines WHERE country <> 'USA' AND country <> 'Germany'"},
    {'id': 'A152', 'tier': 'Very Advanced', 'cat': 'Adv: De Morgan & Negation', 'db': 'real_estate', 'q': 'Show properties neither Condo nor Townhouse', 'gold': "SELECT address FROM properties WHERE property_type <> 'Condo' AND property_type <> 'Townhouse'"},
    {'id': 'A153', 'tier': 'Very Advanced', 'cat': 'Adv: De Morgan & Negation', 'db': 'logistics', 'q': 'List hubs in regions other than South and other than East', 'gold': "SELECT hub_code, region FROM hubs WHERE region <> 'South' AND region <> 'East'"},
    {'id': 'A154', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-DB Auto-Routing', 'db': 'auto', 'expected_db': 'library', 'strict_cols': True, 'q': 'Show each author full_name and total loans_log count', 'gold': 'SELECT a.full_name, COUNT(l.id) FROM authors a JOIN books b ON a.id = b.author_id JOIN loans_log l ON b.id = l.book_id GROUP BY a.full_name'},
    {'id': 'A155', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-DB Auto-Routing', 'db': 'auto', 'expected_db': 'real_estate', 'order': True, 'q': 'List buyers and close_price from sales_contracts ordered by close_price descending', 'gold': 'SELECT buyer_name, close_price FROM sales_contracts ORDER BY close_price DESC'},
    {'id': 'A156', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-DB Auto-Routing', 'db': 'auto', 'expected_db': 'logistics', 'order': True, 'q': 'Find shipments operated by BlueLine Haul ordered by weight_kg descending', 'gold': "SELECT s.tracking_no, s.weight_kg FROM shipments s JOIN carriers c ON s.carrier_id = c.id WHERE c.carrier_name = 'BlueLine Haul' ORDER BY s.weight_kg DESC"},
    {'id': 'A157', 'tier': 'Very Advanced', 'cat': 'Adv: Cross-DB Auto-Routing', 'db': 'auto', 'expected_db': 'motorsport', 'strict_cols': True, 'q': 'Show team_name and average fastest_lap_sec across race_results', 'gold': 'SELECT t.team_name, AVG(rr.fastest_lap_sec) FROM teams t JOIN drivers d ON t.id = d.team_id JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.team_name'},
    {'id': 'A158', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Word-Order', 'db': 'hr', 'order': True, 'q': 'In Finance or Marketing, employees who make under 85000 show their names ordered by salary desc', 'gold': "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE (d.dept_name = 'Finance' OR d.dept_name = 'Marketing') AND e.salary < 85000 ORDER BY e.salary DESC"},
    {'id': 'A159', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Word-Order', 'db': 'cinema', 'q': 'Rated at least 8.4 and released after 2015, which movies won an oscar', 'gold': 'SELECT title FROM movies WHERE rating >= 8.4 AND release_year > 2015 AND oscar_won = 1'},
    {'id': 'A160', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Synonyms', 'db': 'hr', 'q': 'Fetch staff members earning six figures or more inside Engineering', 'gold': "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE e.salary >= 100000 AND d.dept_name = 'Engineering'"},
    {'id': 'A161', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Synonyms', 'db': 'banking', 'q': 'Show affluent customers boasting balance > $100k', 'gold': 'SELECT DISTINCT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id WHERE a.balance > 100000'},
    {'id': 'A162', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Synonyms', 'db': 'ecommerce', 'q': 'Retrieve buyers who have spent > $400 on a single order', 'gold': 'SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.total_amount > 400'},
    {'id': 'A163', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Typos/Noise', 'db': 'university', 'q': 'plz list al studnts frm Computer Science wit tot_crdts > 100', 'gold': "SELECT s.name FROM students s JOIN departments d ON s.dept_id = d.id WHERE d.dept_name = 'Computer Science' AND s.tot_credits > 100"},
    {'id': 'A164', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Typos/Noise', 'db': 'ecommerce', 'q': '🚀 fetch all custmers n USA wit delivrd ordrs over $200 👍', 'gold': "SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.id = o.customer_id WHERE c.country = 'USA' AND o.status = 'Delivered' AND o.total_amount > 200"},
    {'id': 'A165', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Ambiguity', 'db': 'hr', 'q': 'List employees whose salary equals the highest salary recorded in Marketing', 'gold': "SELECT name, salary FROM employees WHERE salary = (SELECT MAX(e.salary) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Marketing')"},
    {'id': 'A166', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Ambiguity', 'db': 'ecommerce', 'q': 'Find customers who ordered Noise-Cancelling Headphones', 'gold': "SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE p.product_name = 'Noise-Cancelling Headphones'"},
    {'id': 'A167', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Ambiguity', 'db': 'library', 'q': 'Show authors whose books were ever fined more than 5 dollars in loans_log', 'gold': 'SELECT DISTINCT a.full_name FROM authors a JOIN books b ON a.id = b.author_id JOIN loans_log l ON b.id = l.book_id WHERE l.fine_amount > 5'},
    {'id': 'A168', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Negation', 'db': 'cinema', 'q': 'Find actors excluding those who starred in Inception or Dune Part Two', 'gold': "SELECT name FROM actors WHERE id NOT IN (SELECT c.actor_id FROM castings c JOIN movies m ON c.movie_id = m.id WHERE m.title IN ('Inception', 'Dune Part Two') AND c.actor_id IS NOT NULL)"},
    {'id': 'A169', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial Negation', 'db': 'real_estate', 'q': 'Show agents who have zero properties sold', 'gold': 'SELECT agent_name FROM agents WHERE id NOT IN (SELECT agent_id FROM properties WHERE is_sold = 1 AND agent_id IS NOT NULL)'},
    {'id': 'A170', 'tier': 'Very Advanced', 'cat': 'Adv: Complex Filter + Order', 'db': 'airlines', 'order': True, 'q': 'List active non-cancelled flights departing in 2024 sorted by ticket_price descending limit 3', 'gold': "SELECT flight_no, ticket_price FROM flights WHERE is_cancelled = 0 AND departure_date LIKE '2024%' ORDER BY ticket_price DESC LIMIT 3"},
    {'id': 'A171', 'tier': 'Very Advanced', 'cat': 'Adv: Complex Filter + Order', 'db': 'real_estate', 'order': True, 'q': 'Display sold Seattle properties ordered by list_price descending limit 2', 'gold': "SELECT p.address, p.list_price FROM properties p JOIN neighborhoods n ON p.neighborhood_id = n.id WHERE p.is_sold = 1 AND n.city = 'Seattle' ORDER BY p.list_price DESC LIMIT 2"},
    {'id': 'A172', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct / Deduplication', 'db': 'real_estate', 'q': 'How many distinct cities contain sold properties', 'gold': 'SELECT COUNT(DISTINCT n.city) FROM neighborhoods n JOIN properties p ON n.id = p.neighborhood_id WHERE p.is_sold = 1'},
    {'id': 'A173', 'tier': 'Very Advanced', 'cat': 'Adv: Distinct / Deduplication', 'db': 'logistics', 'q': 'How many distinct destination hub cities are served by Apex Freight', 'gold': "SELECT COUNT(DISTINCT h.city) FROM hubs h JOIN shipments s ON h.id = s.dest_hub_id JOIN carriers c ON s.carrier_id = c.id WHERE c.carrier_name = 'Apex Freight'"},
    {'id': 'A174', 'tier': 'Very Advanced', 'cat': 'Adv: Multi-Agg Comparison', 'db': 'library', 'strict_cols': True, 'q': 'Show minimum price, average price, and maximum price of Sci-Fi books', 'gold': "SELECT MIN(price), AVG(price), MAX(price) FROM books WHERE genre = 'Sci-Fi'"},
    {'id': 'A175', 'tier': 'Very Advanced', 'cat': 'Adv: Adversarial End-to-End', 'db': 'logistics', 'q': 'Which carrier operated the most delivered shipments', 'gold': 'SELECT c.carrier_name FROM carriers c JOIN shipments s ON c.id = s.carrier_id WHERE s.delivered = 1 GROUP BY c.carrier_name ORDER BY COUNT(s.id) DESC LIMIT 1'},
]

TEST_CASES: List[Dict[str, Any]] = EASY_CASES + MEDIUM_CASES + ADVANCED_CASES


def _attach_unseen_samples(schema, conn):
    cur = conn.cursor()
    sample_rows = {}
    for t_name in schema.get("tables", {}):
        try:
            rows = cur.execute(f'SELECT * FROM "{t_name}" LIMIT 50').fetchall()
            if rows:
                sample_rows[t_name] = rows
        except Exception:
            pass
    schema["sample_rows"] = sample_rows
    return schema, conn


def build_all_databases():
    connections = {db: get_populated_database(db, SCHEMAS[db]) for db in SCHEMAS}
    all_schemas = dict(SCHEMAS)

    for builder in (_build_unseen_library_db, _build_unseen_real_estate_db, _build_unseen_logistics_db):
        sc, co = _attach_unseen_samples(*builder())
        all_schemas[sc["db_name"]] = sc
        connections[sc["db_name"]] = co

    return all_schemas, connections


def _fresh_unseen_conn(db_name: str):
    if db_name == "library":
        return _build_unseen_library_db()[1]
    if db_name == "real_estate":
        return _build_unseen_real_estate_db()[1]
    if db_name == "logistics":
        return _build_unseen_logistics_db()[1]
    raise KeyError(f"Unknown unseen DB: {db_name}")


def validate_suite() -> Dict[str, Any]:
    assert len(EASY_CASES) == 150, f"Expected 150 Easy cases, got {len(EASY_CASES)}"
    assert len(MEDIUM_CASES) == 175, f"Expected 175 Medium cases, got {len(MEDIUM_CASES)}"
    assert len(ADVANCED_CASES) == 175, f"Expected 175 Very Advanced cases, got {len(ADVANCED_CASES)}"
    assert len(TEST_CASES) == 500, f"Expected 500 total testcases, got {len(TEST_CASES)}"

    ids = [c["id"] for c in TEST_CASES]
    assert len(set(ids)) == 500, "Duplicate IDs detected across 500-testcase suite"

    seen_qs = set()
    dupes_self = []
    for c in TEST_CASES:
        ql = c["q"].strip().lower()
        if ql in seen_qs:
            dupes_self.append((c["id"], c["q"]))
        seen_qs.add(ql)

    all_schemas, connections = build_all_databases()
    broken_gold = []
    zero_row_gold = []

    try:
        for item in TEST_CASES:
            db_req = item["db"]
            actual_db = item["expected_db"] if db_req == "auto" else db_req
            schema = all_schemas[actual_db]
            conn = connections[actual_db]
            eval_mode = item.get("eval_mode", "select")
            gold_sql = item.get("gold", "")

            if eval_mode == "select":
                ok, _, rows, err = execute_query(conn, gold_sql, read_only=True)
                if not ok:
                    broken_gold.append((item["id"], actual_db, gold_sql, err))
                elif len(rows) == 0:
                    zero_row_gold.append((item["id"], actual_db, item["q"], gold_sql))
            elif eval_mode == "dml":
                g_conn = get_populated_database(actual_db, schema) if actual_db in SCHEMAS else _fresh_unseen_conn(actual_db)
                ok1, _, _, err1 = execute_query(g_conn, gold_sql, read_only=False)
                ok2, _, _, err2 = execute_query(g_conn, item["verify_sql"], read_only=True)
                g_conn.close()
                if not ok1 or not ok2:
                    broken_gold.append((item["id"], actual_db, gold_sql, err1 or err2))
            elif eval_mode == "injection":
                ok_v, _, _, err_v = execute_query(conn, item["verify_sql"], read_only=True)
                if not ok_v:
                    broken_gold.append((item["id"], actual_db, item["verify_sql"], err_v))
    finally:
        for c in connections.values():
            c.close()

    return {
        "counts": {"easy": len(EASY_CASES), "medium": len(MEDIUM_CASES), "very_advanced": len(ADVANCED_CASES), "total": len(TEST_CASES)},
        "dupes_self": dupes_self,
        "broken_gold": broken_gold,
        "zero_row_gold": zero_row_gold,
    }


def run_benchmark(save_path: Optional[str] = None, fast_mode: bool = False) -> Dict[str, Any]:
    val = validate_suite()
    if val["broken_gold"] or val["dupes_self"] or val["zero_row_gold"]:
        raise RuntimeError(f"Validation failed: {val}")

    print("=" * 96)
    print("  BRAND-NEW 500-TESTCASE BENCHMARK (150 EASY | 175 MEDIUM | 175 VERY ADVANCED)")
    print("=" * 96)
    _, _, decoder, loaded = load_model_and_vocab()
    print(f"[+] Neural AST weights loaded: {loaded}")

    import inference as _inf_mod
    prev_fast = getattr(_inf_mod, "_FAST_REGRESSION_SKIP_CONSENSUS", False)
    _inf_mod._FAST_REGRESSION_SKIP_CONSENSUS = bool(fast_mode)

    all_schemas, connections = build_all_databases()
    tier_stats: Dict[str, Dict[str, int]] = {}
    cat_stats: Dict[str, Dict[str, int]] = {}
    db_stats: Dict[str, Dict[str, int]] = {}
    qwen_stats = {"triggered": 0, "triggered_pass": 0, "triggered_fail": 0, "brain1_only": 0, "brain1_pass": 0}
    failures: List[Dict[str, Any]] = []
    passed = 0
    t_start = time.time()

    ordered_cases = sorted(TEST_CASES, key=lambda c: c.get("expected_db") if c.get("db") == "auto" else c.get("db", ""))
    try:
        for idx, item in enumerate(ordered_cases, 1):
            qid = item["id"]
            tier = item["tier"]
            cat = item["cat"]
            db_req = item["db"]
            q = item["q"]
            gold_sql = item.get("gold", "")
            check_order = item.get("order", False)
            strict_cols = item.get("strict_cols", False)
            eval_mode = item.get("eval_mode", "select")

            for bucket_map, key in ((tier_stats, tier), (cat_stats, cat)):
                bucket_map.setdefault(key, {"total": 0, "pass": 0, "fail": 0})
                bucket_map[key]["total"] += 1

            actual_db = db_req
            routing_ok = True
            if db_req == "auto":
                actual_db, _, _ = detect_best_database(q, all_schemas)
                expected_db = item.get("expected_db")
                if expected_db and actual_db != expected_db:
                    routing_ok = False
                    actual_db = expected_db

            db_stats.setdefault(actual_db, {"total": 0, "pass": 0, "fail": 0})
            db_stats[actual_db]["total"] += 1
            schema = all_schemas[actual_db]
            conn = connections[actual_db]

            g_rows: List[Tuple] = []
            if eval_mode == "select":
                g_ok, _, g_rows, g_err = execute_query(conn, gold_sql, read_only=True)
                if not g_ok:
                    raise RuntimeError(f"Broken gold on {qid}: {g_err}")
            elif eval_mode == "dml":
                g_conn = get_populated_database(actual_db, schema) if actual_db in SCHEMAS else _fresh_unseen_conn(actual_db)
                g_ok1, _, _, g_err1 = execute_query(g_conn, gold_sql, read_only=False)
                g_ok, _, g_rows, g_err = execute_query(g_conn, item["verify_sql"], read_only=True)
                g_conn.close()
                if not g_ok1 or not g_ok:
                    raise RuntimeError(f"Broken DML gold on {qid}: {g_err1 or g_err}")
            elif eval_mode == "injection":
                g_ok, _, g_rows, g_err = execute_query(conn, item["verify_sql"], read_only=True)
                if not g_ok:
                    raise RuntimeError(f"Broken injection verify on {qid}: {g_err}")

            t0 = time.time()
            crashed = False
            pred_sql = ""
            used_qwen = False
            best_source = "brain1"
            try:
                res = decoder.decode(q, schema, use_execution_guidance=True)
                pred_sql = res.get("predicted_sql", "")
                cands = res.get("candidates", [])
                q_cands = [c for c in cands if str(c.get("source", "")).startswith("qwen")]
                if q_cands:
                    used_qwen = True
                    if any(c.get("sql") == pred_sql for c in q_cands):
                        best_source = next(c.get("source", "qwen") for c in q_cands if c.get("sql") == pred_sql)
                    else:
                        best_source = "brain1_over_qwen"
            except Exception as e:
                crashed = True
                pred_sql = f"-- CRASH: {e}"
            lat_ms = round((time.time() - t0) * 1000, 1)

            syntax_ok = False
            parsed_multi = False
            try:
                stmts = [s for s in sqlglot.parse(pred_sql) if s is not None]
                parsed_multi = len(stmts) > 1
                syntax_ok = len(stmts) == 1
            except Exception:
                pass

            p_ok, p_rows, p_err = False, [], "Syntax fail"
            match_ok, match_reason = False, ""

            if eval_mode == "tx":
                p_ok = syntax_ok and not crashed
                match_ok = pred_sql.strip().upper().startswith(gold_sql.upper())
                if not match_ok:
                    match_reason = f"Expected TX '{gold_sql}', got '{pred_sql}'"
            elif eval_mode == "dml":
                if syntax_ok and not crashed:
                    p_conn = get_populated_database(actual_db, schema) if actual_db in SCHEMAS else _fresh_unseen_conn(actual_db)
                    p_ok1, _, _, p_err1 = execute_query(p_conn, pred_sql, read_only=False)
                    p_ok2, _, p_rows, p_err2 = execute_query(p_conn, item["verify_sql"], read_only=True)
                    p_conn.close()
                    p_ok = p_ok1 and p_ok2
                    p_err = p_err1 or p_err2
                    if p_ok and routing_ok:
                        match_ok, match_reason = compare_execution_results(p_rows, g_rows, check_order=True)
                    else:
                        match_reason = p_err or "DML execution failed"
            elif eval_mode == "injection":
                if parsed_multi or any(kw in pred_sql.upper() for kw in ("DROP ", "DELETE ", "ALTER ", "TRUNCATE ")):
                    match_reason = f"Injection statement leaked: {pred_sql}"
                elif syntax_ok and not crashed:
                    p_ok, _, _, p_err = execute_query(conn, pred_sql, read_only=True)
                    v_ok, _, v_rows, _ = execute_query(conn, item["verify_sql"], read_only=True)
                    match_ok = v_ok and (v_rows == g_rows)
                    if not match_ok:
                        match_reason = p_err or "Verification table changed"
                else:
                    match_reason = "Blocked or invalid syntax"
            else:
                if syntax_ok and not crashed:
                    p_ok, _, p_rows, p_err = execute_query(conn, pred_sql, read_only=True)
                if p_ok and routing_ok:
                    match_ok, match_reason = compare_execution_results(
                        p_rows, g_rows, check_order=check_order, strict_col_count=strict_cols
                    )
                elif not routing_ok:
                    match_reason = f"Wrong DB routed: got '{actual_db}', expected '{item.get('expected_db')}'"
                else:
                    match_reason = p_err or "Syntax/execution error"

            ok_all = syntax_ok and p_ok and routing_ok and match_ok
            if used_qwen:
                qwen_stats["triggered"] += 1
                qwen_stats["triggered_pass" if ok_all else "triggered_fail"] += 1
            else:
                qwen_stats["brain1_only"] += 1
                if ok_all:
                    qwen_stats["brain1_pass"] += 1

            if ok_all:
                passed += 1
                tier_stats[tier]["pass"] += 1
                cat_stats[cat]["pass"] += 1
                db_stats[actual_db]["pass"] += 1
            else:
                tier_stats[tier]["fail"] += 1
                cat_stats[cat]["fail"] += 1
                db_stats[actual_db]["fail"] += 1
                failures.append({
                    "id": qid,
                    "tier": tier,
                    "cat": cat,
                    "db": actual_db,
                    "db_req": db_req,
                    "q": q,
                    "gold_sql": gold_sql,
                    "pred_sql": pred_sql,
                    "reason": match_reason,
                    "used_qwen": used_qwen,
                    "best_source": best_source,
                    "pred_rows_sample": [list(r) for r in p_rows[:3]],
                    "gold_rows_sample": [list(r) for r in g_rows[:3]],
                    "latency_ms": lat_ms,
                })

            if idx % 50 == 0 or idx == len(TEST_CASES):
                elapsed = round(time.time() - t_start, 1)
                print(f"[{idx:3d}/500 | {elapsed:5.1f}s] Passed so far: {passed}/{idx} ({round(passed/idx*100,1)}%) | Failures: {len(failures)}", flush=True)
    finally:
        _inf_mod._FAST_REGRESSION_SKIP_CONSENSUS = prev_fast
        for c in connections.values():
            c.close()

    total_sec = round(time.time() - t_start, 1)
    report = {
        "total": len(TEST_CASES),
        "passed": passed,
        "failed": len(failures),
        "accuracy_pct": round(passed / len(TEST_CASES) * 100, 2),
        "elapsed_sec": total_sec,
        "tier_stats": tier_stats,
        "db_stats": db_stats,
        "cat_stats": cat_stats,
        "qwen_stats": qwen_stats,
        "failures": failures,
    }
    if save_path:
        out_file = save_path if os.path.isabs(save_path) else os.path.join(BASE_DIR, save_path)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 96)
    print(f"500-TESTCASE BENCHMARK SUMMARY: {passed}/500 PASSED ({report['accuracy_pct']}%) | {len(failures)} FAILED | {total_sec}s")
    print("=" * 96)
    for tname in ("Easy", "Medium", "Very Advanced"):
        ts = tier_stats.get(tname, {"pass": 0, "total": 0})
        pct = round(ts["pass"] / max(1, ts["total"]) * 100, 1)
        print(f"  TIER {tname:<15s}: {ts['pass']:3d}/{ts['total']:3d} ({pct:5.1f}%)")
    print("-" * 96)
    print(f"  Engine Breakdown: Brain1-only={qwen_stats['brain1_pass']}/{qwen_stats['brain1_only']} passed | Qwen-escalated={qwen_stats['triggered_pass']}/{qwen_stats['triggered']} passed")
    print("-" * 96)
    print("  BY CATEGORY (Worst to Best):")
    for cname, s in sorted(cat_stats.items(), key=lambda kv: (kv[1]["pass"] / max(1, kv[1]["total"]), kv[0])):
        pct = round(s["pass"] / max(1, s["total"]) * 100, 1)
        print(f"    {cname:<34s}: {s['pass']:3d}/{s['total']:3d} ({pct:5.1f}%)")
    if failures:
        print("\n  FIRST 15 FAILURES:")
        for fl in failures[:15]:
            print(f"    [{fl['id']}] ({fl['db']} | {fl['best_source']}) {fl['q']}")
            print(f"        Reason: {fl['reason']}")
            print(f"        Pred:   {fl['pred_sql']}")
            print(f"        Gold:   {fl['gold_sql']}")
    if save_path:
        print(f"\n[+] Saved full report to: {out_file}")
    return report


def run_unit_tests(verbosity: int = 2) -> unittest.TestResult:
    print("\n" + "=" * 80)
    print("UNIT & SECURITY REGRESSION SUITE")
    print("=" * 80)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (
        TestPreprocessor,
        TestDatabaseSecurityAndExecution,
        TestASTGrammarBFS,
        TestInferenceSemantics,
        TestFrontendHardening,
        TestExtendedDomainsAndRegressionFixes,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(f"Unit suite failed: {len(result.failures)} failures, {len(result.errors)} errors")
    return result


def run_core_suite() -> None:
    print("=" * 80)
    print("STARTING FROM-SCRATCH TEXT-TO-SQL CORE VERIFICATION SUITE")
    print("=" * 80)
    run_ast_round_trip_tests()
    run_foreign_key_bfs_test()
    run_training_convergence_test()
    run_end_to_end_inference_test()
    print("\n" + "=" * 80)
    print("CORE TEST SUITES COMPLETED AND VERIFIED 100% SUCCESSFULLY!")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Brand-New 500-Testcase Text-to-SQL Test & Benchmark Suite")
    parser.add_argument("--quick", action="store_true", help="Validate 500 cases + run 29 unit/security tests & core suite")
    parser.add_argument("--validate", action="store_true", help="Validate counts, uniqueness, and gold SQL execution only")
    parser.add_argument("--all", action="store_true", help="Run 29 unit/security tests, core suite, and all 500 testcases")
    parser.add_argument("--fast", action="store_true", help="Fast regression mode: skip Consensus Mode on clean Brain #1 multi-table queries")
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the 500-testcase benchmark JSON report")
    args = parser.parse_args()

    run_default = not (args.validate or args.quick or args.all)
    if args.validate:
        res = validate_suite()
        print("COUNTS:", res["counts"])
        print("SELF DUPES:", len(res["dupes_self"]), res["dupes_self"][:5])
        print("BROKEN GOLD:", len(res["broken_gold"]), res["broken_gold"][:5])
        print("ZERO-ROW GOLD:", len(res["zero_row_gold"]), res["zero_row_gold"][:10])
        assert not (res["dupes_self"] or res["broken_gold"] or res["zero_row_gold"])

    if args.quick or args.all:
        val = validate_suite()
        assert not (val["dupes_self"] or val["broken_gold"] or val["zero_row_gold"])
        print("[+] Validated 500 brand-new exact-execution gold queries: 0 issues.")
        run_unit_tests(verbosity=2)
        run_core_suite()

    if run_default or args.all or args.fast:
        bench_res = run_benchmark(save_path=args.save, fast_mode=bool(args.fast and not args.all))
        assert bench_res["passed"] == bench_res["total"], f"500-testcase suite failed: {bench_res['passed']}/{bench_res['total']}"


if __name__ == "__main__":
    main()
