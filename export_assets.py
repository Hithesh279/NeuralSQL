import json
import os
import sqlite3
import sys
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_generator import SCHEMAS
from database import BUILTIN_DISPLAY_NAMES, SEED_DATA, quote_ident

GLOSSARY_PATH = os.path.join(PROJECT_ROOT, "schema_descriptions.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "web_static", "data", "schemas.json")

STARTER_QUESTIONS: Dict[str, List[Dict[str, str]]] = {
    "hr": [
        {
            "question": "Find employees whose salary is greater than the average salary",
            "sql": "SELECT name, salary FROM employees WHERE salary > (SELECT AVG(salary) FROM employees) ORDER BY salary DESC",
        },
        {
            "question": "Show each department name and average employee salary",
            "sql": "SELECT d.dept_name, ROUND(AVG(e.salary), 2) AS avg_salary FROM departments d INNER JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name ORDER BY avg_salary DESC",
        },
        {
            "question": "Find the top 3 highest paid active employees",
            "sql": "SELECT name, salary, age FROM employees WHERE is_active = 1 ORDER BY salary DESC LIMIT 3",
        },
    ],
    "ecommerce": [
        {
            "question": "Find products with price higher than the average product price",
            "sql": "SELECT product_name, price, stock_qty FROM products WHERE price > (SELECT AVG(price) FROM products) ORDER BY price DESC",
        },
        {
            "question": "Show total revenue per product ordered from highest to lowest",
            "sql": "SELECT p.product_name, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue FROM products p INNER JOIN order_items oi ON p.id = oi.product_id GROUP BY p.product_name ORDER BY total_revenue DESC",
        },
        {
            "question": "Find customers who have placed more than 1 order",
            "sql": "SELECT c.name, c.country, COUNT(o.id) AS order_count FROM customers c INNER JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name, c.country HAVING COUNT(o.id) > 1",
        },
    ],
    "university": [
        {
            "question": "Top two highest-paid instructors in each department",
            "sql": "WITH ranked AS (SELECT instructors.name, instructors.salary, departments.dept_name, DENSE_RANK() OVER (PARTITION BY instructors.dept_id ORDER BY instructors.salary DESC) AS rank FROM instructors INNER JOIN departments ON instructors.dept_id = departments.id) SELECT name, salary, dept_name, rank FROM ranked WHERE rank <= 2",
        },
        {
            "question": "Total enrollments in each department",
            "sql": "SELECT d.dept_name, COUNT(e.id) AS total_enrollments FROM departments d LEFT JOIN courses c ON d.id = c.dept_id LEFT JOIN enrollments e ON c.id = e.course_id GROUP BY d.dept_name ORDER BY total_enrollments DESC",
        },
        {
            "question": "Find students enrolled in more than one course",
            "sql": "SELECT s.name, s.tot_credits, COUNT(e.id) AS course_count FROM students s INNER JOIN enrollments e ON s.id = e.student_id GROUP BY s.id, s.name, s.tot_credits HAVING COUNT(e.id) > 1",
        },
    ],
    "banking": [
        {
            "question": "Show total balance by customer sorted highest first",
            "sql": "SELECT c.name, c.credit_score, ROUND(SUM(a.balance), 2) AS total_balance FROM customers c INNER JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name, c.credit_score ORDER BY total_balance DESC",
        },
        {
            "question": "Find total transaction amount by transaction type",
            "sql": "SELECT txn_type, COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS total_amount FROM transactions GROUP BY txn_type ORDER BY total_amount DESC",
        },
        {
            "question": "Find customers with credit score above 750",
            "sql": "SELECT name, credit_score, city FROM customers WHERE credit_score > 750 ORDER BY credit_score DESC",
        },
    ],
    "healthcare": [
        {
            "question": "Show each department and number of doctors",
            "sql": "SELECT d.dept_name, COUNT(doc.id) AS doctor_count FROM departments d LEFT JOIN doctors doc ON d.id = doc.dept_id GROUP BY d.dept_name ORDER BY doctor_count DESC",
        },
        {
            "question": "Find completed appointments with patient and doctor names",
            "sql": "SELECT p.name AS patient_name, doc.name AS doctor_name, a.appt_date FROM appointments a INNER JOIN patients p ON a.patient_id = p.id INNER JOIN doctors doc ON a.doctor_id = doc.id WHERE a.status = 'Completed' ORDER BY a.appt_date DESC",
        },
        {
            "question": "Find patients older than 30 ordered by age descending",
            "sql": "SELECT name, age, gender, admission_date FROM patients WHERE age > 30 ORDER BY age DESC",
        },
    ],
    "airlines": [
        {
            "question": "Show each airline name and total active flights",
            "sql": "SELECT a.airline_name, COUNT(f.id) AS active_flights FROM airlines a LEFT JOIN flights f ON a.id = f.airline_id AND f.is_cancelled = 0 GROUP BY a.airline_name ORDER BY active_flights DESC",
        },
        {
            "question": "Show flights with origin and destination airport codes",
            "sql": "SELECT f.flight_no, orig.code AS origin_code, dest.code AS dest_code, f.ticket_price FROM flights f INNER JOIN airports orig ON f.origin_airport_id = orig.id INNER JOIN airports dest ON f.dest_airport_id = dest.id ORDER BY f.ticket_price DESC",
        },
        {
            "question": "Find passengers who have never made a booking",
            "sql": "SELECT full_name, nationality, loyalty_tier FROM passengers WHERE id NOT IN (SELECT DISTINCT passenger_id FROM bookings WHERE passenger_id IS NOT NULL)",
        },
    ],
    "cinema": [
        {
            "question": "Find movies with rating above 8.0 ordered by box office descending",
            "sql": "SELECT title, genre, release_year, box_office, rating FROM movies WHERE rating > 8.0 ORDER BY box_office DESC",
        },
        {
            "question": "Show each director and average rating of their movies",
            "sql": "SELECT d.name AS director_name, ROUND(AVG(m.rating), 2) AS avg_rating, COUNT(m.id) AS movie_count FROM directors d INNER JOIN movies m ON d.id = m.director_id GROUP BY d.name ORDER BY avg_rating DESC",
        },
        {
            "question": "Show total tickets sold per movie",
            "sql": "SELECT m.title, SUM(s.tickets_sold) AS total_tickets FROM movies m INNER JOIN screenings s ON m.id = s.movie_id GROUP BY m.title ORDER BY total_tickets DESC",
        },
    ],
    "motorsport": [
        {
            "question": "Show each team name and total points scored",
            "sql": "SELECT t.team_name, ROUND(SUM(rr.points), 2) AS total_points FROM teams t INNER JOIN drivers d ON t.id = d.team_id INNER JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.team_name ORDER BY total_points DESC",
        },
        {
            "question": "Find drivers ordered by salary descending",
            "sql": "SELECT d.name, t.team_name, d.nationality, d.salary FROM drivers d INNER JOIN teams t ON d.team_id = t.id ORDER BY d.salary DESC",
        },
        {
            "question": "Find race results where dnf_reason is not null",
            "sql": "SELECT d.name AS driver_name, r.race_name, rr.dnf_reason FROM race_results rr INNER JOIN drivers d ON rr.driver_id = d.id INNER JOIN races r ON rr.race_id = r.id WHERE rr.dnf_reason IS NOT NULL",
        },
    ],
    "enterprise_saas": [
        {
            "question": "Find each user and their manager name",
            "sql": "SELECT u.name AS user_name, u.role, COALESCE(m.name, 'Top-Level') AS manager_name FROM users u LEFT JOIN users m ON u.manager_id = m.id",
        },
        {
            "question": "Find organizations with unresolved support tickets",
            "sql": "SELECT o.org_name, COUNT(st.id) AS open_tickets FROM organizations o INNER JOIN support_tickets st ON o.id = st.org_id WHERE st.is_resolved = 0 GROUP BY o.org_name ORDER BY open_tickets DESC",
        },
        {
            "question": "Show active subscriptions with plan name and monthly price",
            "sql": "SELECT o.org_name, p.plan_name, p.monthly_price, s.seats_used FROM subscriptions s INNER JOIN organizations o ON s.org_id = o.id INNER JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active' ORDER BY p.monthly_price DESC",
        },
    ],
}


def map_sqlite_type(col_type: str) -> str:
    upper = col_type.upper()
    if "INT" in upper or "BOOL" in upper:
        return "INTEGER"
    if "DECIMAL" in upper or "FLOAT" in upper or "REAL" in upper or "DOUBLE" in upper:
        return "REAL"
    return "TEXT"


def format_sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def build_ddl(schema_dict: Dict[str, Any]) -> str:
    tables = schema_dict.get("tables", {})
    fks = schema_dict.get("foreign_keys", {})
    statements: List[str] = []

    for table_name, table_info in tables.items():
        cols = table_info.get("columns", [])
        pk = table_info.get("primary_key")
        col_lines: List[str] = []
        for col_name, col_type in cols:
            sql_type = map_sqlite_type(col_type)
            pk_suffix = " PRIMARY KEY" if pk and col_name == pk else ""
            col_lines.append(f"  {quote_ident(col_name)} {sql_type}{pk_suffix}")

        seen_fks = set()
        for parent_table, from_col, to_col in fks.get(table_name, []):
            if parent_table == table_name and from_col == "id":
                continue
            if not any(c[0] == from_col for c in cols):
                continue
            fk_key = (from_col, parent_table, to_col)
            if fk_key in seen_fks:
                continue
            seen_fks.add(fk_key)
            col_lines.append(
                f"  FOREIGN KEY ({quote_ident(from_col)}) REFERENCES {quote_ident(parent_table)}({quote_ident(to_col)})"
            )

        body = ",\n".join(col_lines)
        statements.append(f"CREATE TABLE {quote_ident(table_name)} (\n{body}\n);")

    return "\n\n".join(statements)


def build_seed_inserts(db_id: str, schema_dict: Dict[str, Any]) -> List[str]:
    db_seeds = SEED_DATA.get(db_id, {})
    inserts: List[str] = []
    for table_name in schema_dict.get("tables", {}):
        rows = db_seeds.get(table_name, [])
        for row in rows:
            vals = ", ".join(format_sql_literal(v) for v in row)
            inserts.append(f"INSERT INTO {quote_ident(table_name)} VALUES ({vals});")
    return inserts


def verify_database_export(db_entry: Dict[str, Any]) -> int:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(db_entry["ddl"])
        for stmt in db_entry["seed_sql"]:
            conn.execute(stmt)
        conn.commit()

        verified_count = 0
        for starter in db_entry["starter_questions"]:
            cur = conn.execute(starter["sql"])
            cur.fetchall()
            verified_count += 1
        return verified_count
    finally:
        conn.close()


def export_all() -> Dict[str, Any]:
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        glossaries: Dict[str, List[str]] = json.load(f)

    databases: Dict[str, Any] = {}
    total_starters = 0

    for db_id, schema_dict in SCHEMAS.items():
        ddl = build_ddl(schema_dict)
        seed_sql = build_seed_inserts(db_id, schema_dict)
        starters = STARTER_QUESTIONS.get(db_id, [])
        if len(starters) != 3:
            raise ValueError(f"Expected 3 starter questions for '{db_id}', got {len(starters)}")

        entry = {
            "db_id": db_id,
            "display_name": BUILTIN_DISPLAY_NAMES.get(db_id, db_id.upper()),
            "tables": schema_dict.get("tables", {}),
            "foreign_keys": schema_dict.get("foreign_keys", {}),
            "ddl": ddl,
            "glossary": glossaries.get(db_id, []),
            "seed_sql": seed_sql,
            "starter_questions": starters,
        }
        verified = verify_database_export(entry)
        total_starters += verified
        databases[db_id] = entry

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    payload = {
        "version": "1.0.0",
        "databases": databases,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Exported {len(databases)} databases and verified {total_starters} starter queries "
        f"with 0 SQLite errors -> {OUTPUT_PATH}"
    )
    return payload


if __name__ == "__main__":
    export_all()
