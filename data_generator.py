"""
data_generator.py: Context-Free Grammar (CFG) synthetic dataset generator
covering all 5 SQL tiers across 5 realistic database schemas, plus
loader adapters for Spider, WikiSQL, and multi-table SQL introspection.
"""

import json
import random
from typing import List, Dict, Tuple, Any, Optional

# ==============================================================================
# 5 REALISTIC DATABASE SCHEMAS WITH TABLES, COLUMNS, TYPES, PKs, AND FKs
# ==============================================================================

SCHEMAS: Dict[str, Dict[str, Any]] = {
    "hr": {
        "db_id": "hr",
        "tables": {
            "departments": {
                "columns": [("id", "INT"), ("dept_name", "VARCHAR(100)"), ("budget", "DECIMAL")],
                "primary_key": "id"
            },
            "employees": {
                "columns": [
                    ("id", "INT"), ("name", "VARCHAR(100)"), ("dept_id", "INT"),
                    ("salary", "DECIMAL"), ("hire_date", "DATE"), ("age", "INT"), ("is_active", "BOOLEAN")
                ],
                "primary_key": "id"
            },
            "jobs": {
                "columns": [("id", "INT"), ("title", "VARCHAR(100)"), ("min_salary", "DECIMAL"), ("max_salary", "DECIMAL")],
                "primary_key": "id"
            },
            "salaries": {
                "columns": [("id", "INT"), ("emp_id", "INT"), ("amount", "DECIMAL"), ("effective_date", "DATE")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "employees": [("departments", "dept_id", "id")],
            "salaries": [("employees", "emp_id", "id")],
            "departments": [("employees", "id", "dept_id")]
        }
    },
    "ecommerce": {
        "db_id": "ecommerce",
        "tables": {
            "customers": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("email", "VARCHAR(100)"), ("country", "VARCHAR(50)")],
                "primary_key": "id"
            },
            "products": {
                "columns": [("id", "INT"), ("product_name", "VARCHAR(100)"), ("price", "DECIMAL"), ("stock_qty", "INT")],
                "primary_key": "id"
            },
            "orders": {
                "columns": [("id", "INT"), ("customer_id", "INT"), ("order_date", "DATE"), ("total_amount", "DECIMAL"), ("status", "VARCHAR(50)")],
                "primary_key": "id"
            },
            "order_items": {
                "columns": [("id", "INT"), ("order_id", "INT"), ("product_id", "INT"), ("quantity", "INT"), ("unit_price", "DECIMAL")],
                "primary_key": "id"
            },
            "reviews": {
                "columns": [("id", "INT"), ("product_id", "INT"), ("customer_id", "INT"), ("rating", "INT"), ("comment", "TEXT")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "orders": [("customers", "customer_id", "id")],
            "order_items": [("orders", "order_id", "id"), ("products", "product_id", "id")],
            "reviews": [("products", "product_id", "id"), ("customers", "customer_id", "id")]
        }
    },
    "university": {
        "db_id": "university",
        "tables": {
            "departments": {
                "columns": [("id", "INT"), ("dept_name", "VARCHAR(100)"), ("building", "VARCHAR(100)")],
                "primary_key": "id"
            },
            "instructors": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("dept_id", "INT"), ("salary", "DECIMAL")],
                "primary_key": "id"
            },
            "courses": {
                "columns": [("id", "INT"), ("title", "VARCHAR(100)"), ("dept_id", "INT"), ("credits", "INT")],
                "primary_key": "id"
            },
            "students": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("dept_id", "INT"), ("tot_credits", "INT")],
                "primary_key": "id"
            },
            "enrollments": {
                "columns": [("id", "INT"), ("student_id", "INT"), ("course_id", "INT"), ("grade", "VARCHAR(10)")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "instructors": [("departments", "dept_id", "id")],
            "courses": [("departments", "dept_id", "id")],
            "students": [("departments", "dept_id", "id")],
            "enrollments": [("students", "student_id", "id"), ("courses", "course_id", "id")]
        }
    },
    "banking": {
        "db_id": "banking",
        "tables": {
            "customers": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("credit_score", "INT"), ("city", "VARCHAR(100)")],
                "primary_key": "id"
            },
            "branches": {
                "columns": [("id", "INT"), ("branch_name", "VARCHAR(100)"), ("city", "VARCHAR(100)"), ("assets", "DECIMAL")],
                "primary_key": "id"
            },
            "accounts": {
                "columns": [("id", "INT"), ("customer_id", "INT"), ("branch_id", "INT"), ("balance", "DECIMAL"), ("account_type", "VARCHAR(50)")],
                "primary_key": "id"
            },
            "transactions": {
                "columns": [("id", "INT"), ("account_id", "INT"), ("amount", "DECIMAL"), ("txn_date", "DATE"), ("txn_type", "VARCHAR(50)")],
                "primary_key": "id"
            },
            "loans": {
                "columns": [("id", "INT"), ("customer_id", "INT"), ("branch_id", "INT"), ("loan_amount", "DECIMAL")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "accounts": [("customers", "customer_id", "id"), ("branches", "branch_id", "id")],
            "transactions": [("accounts", "account_id", "id")],
            "loans": [("customers", "customer_id", "id"), ("branches", "branch_id", "id")]
        }
    },
    "healthcare": {
        "db_id": "healthcare",
        "tables": {
            "departments": {
                "columns": [("id", "INT"), ("dept_name", "VARCHAR(100)"), ("floor", "INT")],
                "primary_key": "id"
            },
            "doctors": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("dept_id", "INT"), ("specialty", "VARCHAR(100)")],
                "primary_key": "id"
            },
            "patients": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("age", "INT"), ("gender", "VARCHAR(10)"), ("admission_date", "DATE")],
                "primary_key": "id"
            },
            "appointments": {
                "columns": [("id", "INT"), ("patient_id", "INT"), ("doctor_id", "INT"), ("appt_date", "DATE"), ("status", "VARCHAR(50)")],
                "primary_key": "id"
            },
            "prescriptions": {
                "columns": [("id", "INT"), ("patient_id", "INT"), ("doctor_id", "INT"), ("medication", "VARCHAR(100)"), ("dosage", "VARCHAR(50)")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "doctors": [("departments", "dept_id", "id")],
            "appointments": [("patients", "patient_id", "id"), ("doctors", "doctor_id", "id")],
            "prescriptions": [("patients", "patient_id", "id"), ("doctors", "doctor_id", "id")]
        }
    },
    "airlines": {
        "db_id": "airlines",
        "tables": {
            "airlines": {
                "columns": [("id", "INT"), ("airline_name", "VARCHAR(100)"), ("iata_code", "VARCHAR(10)"), ("country", "VARCHAR(50)"), ("fleet_size", "INT")],
                "primary_key": "id"
            },
            "airports": {
                "columns": [("id", "INT"), ("airport_name", "VARCHAR(100)"), ("code", "VARCHAR(10)"), ("city", "VARCHAR(100)"), ("country", "VARCHAR(50)"), ("elevation_ft", "INT")],
                "primary_key": "id"
            },
            "flights": {
                "columns": [
                    ("id", "INT"), ("flight_no", "VARCHAR(20)"), ("airline_id", "INT"),
                    ("origin_airport_id", "INT"), ("dest_airport_id", "INT"),
                    ("departure_date", "DATE"), ("distance_miles", "INT"),
                    ("ticket_price", "DECIMAL"), ("is_cancelled", "BOOLEAN")
                ],
                "primary_key": "id"
            },
            "passengers": {
                "columns": [("id", "INT"), ("full_name", "VARCHAR(100)"), ("nationality", "VARCHAR(50)"), ("loyalty_tier", "VARCHAR(30)"), ("miles_balance", "INT")],
                "primary_key": "id"
            },
            "bookings": {
                "columns": [("id", "INT"), ("flight_id", "INT"), ("passenger_id", "INT"), ("seat_class", "VARCHAR(30)"), ("baggage_kg", "DECIMAL"), ("booking_date", "DATE"), ("total_paid", "DECIMAL")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "flights": [("airlines", "airline_id", "id"), ("airports", "origin_airport_id", "id"), ("airports", "dest_airport_id", "id")],
            "bookings": [("flights", "flight_id", "id"), ("passengers", "passenger_id", "id")]
        }
    },
    "cinema": {
        "db_id": "cinema",
        "tables": {
            "directors": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("nationality", "VARCHAR(50)"), ("birth_year", "INT")],
                "primary_key": "id"
            },
            "movies": {
                "columns": [
                    ("id", "INT"), ("title", "VARCHAR(150)"), ("director_id", "INT"),
                    ("genre", "VARCHAR(50)"), ("release_year", "INT"),
                    ("duration_mins", "INT"), ("box_office", "DECIMAL"),
                    ("rating", "DECIMAL"), ("oscar_won", "BOOLEAN")
                ],
                "primary_key": "id"
            },
            "actors": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("country", "VARCHAR(50)"), ("birth_year", "INT")],
                "primary_key": "id"
            },
            "castings": {
                "columns": [("id", "INT"), ("movie_id", "INT"), ("actor_id", "INT"), ("role_name", "VARCHAR(100)"), ("fee", "DECIMAL")],
                "primary_key": "id"
            },
            "screenings": {
                "columns": [("id", "INT"), ("movie_id", "INT"), ("theater_city", "VARCHAR(100)"), ("show_date", "DATE"), ("tickets_sold", "INT")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "movies": [("directors", "director_id", "id")],
            "castings": [("movies", "movie_id", "id"), ("actors", "actor_id", "id")],
            "screenings": [("movies", "movie_id", "id")]
        }
    },
    "motorsport": {
        "db_id": "motorsport",
        "tables": {
            "teams": {
                "columns": [("id", "INT"), ("team_name", "VARCHAR(100)"), ("base_country", "VARCHAR(50)"), ("budget_cap", "DECIMAL"), ("championships", "INT")],
                "primary_key": "id"
            },
            "drivers": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("team_id", "INT"), ("nationality", "VARCHAR(50)"), ("car_number", "INT"), ("salary", "DECIMAL")],
                "primary_key": "id"
            },
            "circuits": {
                "columns": [("id", "INT"), ("circuit_name", "VARCHAR(100)"), ("country", "VARCHAR(50)"), ("lap_length_km", "DECIMAL")],
                "primary_key": "id"
            },
            "races": {
                "columns": [("id", "INT"), ("race_name", "VARCHAR(100)"), ("circuit_id", "INT"), ("race_date", "DATE"), ("laps", "INT")],
                "primary_key": "id"
            },
            "race_results": {
                "columns": [("id", "INT"), ("race_id", "INT"), ("driver_id", "INT"), ("finish_position", "INT"), ("points", "DECIMAL"), ("fastest_lap_sec", "DECIMAL"), ("dnf_reason", "VARCHAR(100)")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "drivers": [("teams", "team_id", "id")],
            "races": [("circuits", "circuit_id", "id")],
            "race_results": [("races", "race_id", "id"), ("drivers", "driver_id", "id")]
        }
    },
    "enterprise_saas": {
        "db_id": "enterprise_saas",
        "tables": {
            "organizations": {
                "columns": [("id", "INT"), ("org_name", "VARCHAR(100)"), ("industry", "VARCHAR(50)"), ("country", "VARCHAR(50)"), ("employee_count", "INT")],
                "primary_key": "id"
            },
            "users": {
                "columns": [("id", "INT"), ("name", "VARCHAR(100)"), ("org_id", "INT"), ("manager_id", "INT"), ("role", "VARCHAR(50)"), ("is_active", "BOOLEAN"), ("joined_date", "DATE")],
                "primary_key": "id"
            },
            "plans": {
                "columns": [("id", "INT"), ("plan_name", "VARCHAR(50)"), ("monthly_price", "DECIMAL"), ("max_seats", "INT"), ("sla_hours", "INT")],
                "primary_key": "id"
            },
            "subscriptions": {
                "columns": [("id", "INT"), ("org_id", "INT"), ("plan_id", "INT"), ("start_date", "DATE"), ("status", "VARCHAR(50)"), ("seats_used", "INT")],
                "primary_key": "id"
            },
            "support_tickets": {
                "columns": [("id", "INT"), ("org_id", "INT"), ("assigned_user_id", "INT"), ("priority", "VARCHAR(30)"), ("resolution_hours", "DECIMAL"), ("created_date", "DATE"), ("is_resolved", "BOOLEAN")],
                "primary_key": "id"
            }
        },
        "foreign_keys": {
            "users": [("organizations", "org_id", "id"), ("users", "manager_id", "id")],
            "subscriptions": [("organizations", "org_id", "id"), ("plans", "plan_id", "id")],
            "support_tickets": [("organizations", "org_id", "id"), ("users", "assigned_user_id", "id")]
        }
    }
}


def schema_dict_to_item_list(schema_dict: Dict[str, Any]) -> List[str]:
    """Flattens a schema dict into a sorted list of tables and table.column strings."""
    items: List[str] = []
    tables = schema_dict.get("tables", {})
    for t_name, t_info in sorted(tables.items()):
        items.append(t_name)
        for col_name, _ in t_info.get("columns", []):
            items.append(f"{t_name}.{col_name}")
    return items


def extract_multi_table_schema_from_sql(parsed_ast: Any, db_id: str = "extracted_db") -> Dict[str, Any]:
    """
    Accurately extracts a multi-table schema dict from a parsed sqlglot AST,
    preserving ALL tables, resolving table aliases, and mapping each column to its owning table.
    """
    import sqlglot.expressions as exp

    alias_to_table: Dict[str, str] = {}
    table_cols: Dict[str, List[str]] = {}
    ordered_tables: List[str] = []

    for tbl in parsed_ast.find_all(exp.Table):
        t_name = (tbl.name or "").strip().lower()
        if not t_name:
            continue
        if t_name not in table_cols:
            table_cols[t_name] = []
            ordered_tables.append(t_name)
        if tbl.alias:
            alias_to_table[tbl.alias.strip().lower()] = t_name

    default_tbl = ordered_tables[0] if ordered_tables else "table1"
    if default_tbl not in table_cols:
        table_cols[default_tbl] = []

    for col in parsed_ast.find_all(exp.Column):
        c_name = (col.name or "").strip().lower()
        if not c_name:
            continue
        t_ref = (col.table or "").strip().lower()
        target_tbl = alias_to_table.get(t_ref, t_ref) if t_ref else default_tbl
        if target_tbl not in table_cols:
            table_cols[target_tbl] = []
        if c_name not in table_cols[target_tbl]:
            table_cols[target_tbl].append(c_name)

    tables_dict: Dict[str, Any] = {}
    for t_name, cols in table_cols.items():
        if not cols:
            cols = ["id"]
        tables_dict[t_name] = {
            "columns": [(c, "VARCHAR(100)") for c in cols],
            "primary_key": "id" if "id" in cols else cols[0]
        }

    return {
        "db_id": db_id,
        "tables": tables_dict,
        "foreign_keys": {}
    }


# ==============================================================================
# CFG SYNTHETIC DATA GENERATOR ACROSS ALL 5 TIERS
# ==============================================================================

class SyntheticDataGenerator:
    """Generates pairs of (natural_language_prompt, schema_dict, gold_sql) across all 5 SQL tiers."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.schemas = SCHEMAS

    def generate_tier1_dml(self, schema_key: str) -> Tuple[str, str]:
        """Tier 1: Basic SELECT with WHERE, INSERT INTO, UPDATE SET, DELETE FROM."""
        op = self.rng.choice(["select_where", "insert", "update", "delete"])

        if schema_key == "hr":
            if op == "select_where":
                sal = self.rng.choice([40000, 50000, 60000, 75000])
                nl = f"Find the name and salary of employees with salary greater than {sal} ordered by salary ascending"
                sql = f"SELECT employees.name, employees.salary FROM employees WHERE employees.salary > {sal} ORDER BY employees.salary ASC"
            elif op == "insert":
                nl = "Insert a new department with id 10, dept_name 'Engineering', and budget 500000"
                sql = "INSERT INTO departments (id, dept_name, budget) VALUES (10, 'Engineering', 500000)"
            elif op == "update":
                sal = self.rng.choice([80000, 85000, 90000])
                nl = f"Update the salary of employee with id 1 to {sal}"
                sql = f"UPDATE employees SET salary = {sal} WHERE employees.id = 1"
            else:
                nl = "Delete the employee with id 5"
                sql = "DELETE FROM employees WHERE employees.id = 5"

        elif schema_key == "ecommerce":
            if op == "select_where":
                price = self.rng.choice([20, 50, 100, 200])
                nl = f"Find the product_name and price of products with price less than {price}"
                sql = f"SELECT products.product_name, products.price FROM products WHERE products.price < {price}"
            elif op == "insert":
                nl = "Insert a new customer with id 101, name 'Alice Smith', email 'alice@example.com', and country 'USA'"
                sql = "INSERT INTO customers (id, name, email, country) VALUES (101, 'Alice Smith', 'alice@example.com', 'USA')"
            elif op == "update":
                nl = "Update the status of order with id 20 to 'Shipped'"
                sql = "UPDATE orders SET status = 'Shipped' WHERE orders.id = 20"
            else:
                nl = "Delete all reviews for product with id 3"
                sql = "DELETE FROM reviews WHERE reviews.product_id = 3"

        elif schema_key == "university":
            if op == "select_where":
                credits_val = self.rng.choice([3, 4, 100])
                nl = f"Find the name and tot_credits of students with tot_credits greater than or equal to {credits_val}"
                sql = f"SELECT students.name, students.tot_credits FROM students WHERE students.tot_credits >= {credits_val}"
            elif op == "insert":
                nl = "Insert a new course with id 301, title 'Databases', dept_id 1, and credits 4"
                sql = "INSERT INTO courses (id, title, dept_id, credits) VALUES (301, 'Databases', 1, 4)"
            elif op == "update":
                nl = "Update the salary of instructor with id 2 to 95000"
                sql = "UPDATE instructors SET salary = 95000 WHERE instructors.id = 2"
            else:
                nl = "Delete enrollment with id 42"
                sql = "DELETE FROM enrollments WHERE enrollments.id = 42"

        elif schema_key == "banking":
            if op == "select_where":
                bal = self.rng.choice([5000, 10000, 25000])
                nl = f"Find all accounts with balance greater than {bal}"
                sql = f"SELECT accounts.id, accounts.balance FROM accounts WHERE accounts.balance > {bal}"
            elif op == "insert":
                nl = "Insert a new branch with id 5, branch_name 'Downtown', city 'Chicago', and assets 2000000"
                sql = "INSERT INTO branches (id, branch_name, city, assets) VALUES (5, 'Downtown', 'Chicago', 2000000)"
            elif op == "update":
                nl = "Update the balance of account with id 10 to 12500"
                sql = "UPDATE accounts SET balance = 12500 WHERE accounts.id = 10"
            else:
                nl = "Delete the loan with id 7"
                sql = "DELETE FROM loans WHERE loans.id = 7"

        elif schema_key == "healthcare":
            if op == "select_where":
                age = self.rng.choice([30, 45, 60])
                nl = f"Find the name and age of patients with age greater than {age}"
                sql = f"SELECT patients.name, patients.age FROM patients WHERE patients.age > {age}"
            elif op == "insert":
                nl = "Insert a new doctor with id 15, name 'Dr. Gregory House', dept_id 2, and specialty 'Diagnostics'"
                sql = "INSERT INTO doctors (id, name, dept_id, specialty) VALUES (15, 'Dr. Gregory House', 2, 'Diagnostics')"
            elif op == "update":
                nl = "Update the status of appointment with id 100 to 'Completed'"
                sql = "UPDATE appointments SET status = 'Completed' WHERE appointments.id = 100"
            else:
                nl = "Delete the appointment with id 50"
                sql = "DELETE FROM appointments WHERE appointments.id = 50"

        elif schema_key == "airlines":
            if op == "select_where":
                pr = self.rng.choice([300, 500, 900])
                nl = f"Find flights with ticket_price greater than {pr}"
                sql = f"SELECT flights.flight_no, flights.ticket_price FROM flights WHERE flights.ticket_price > {pr}"
            elif op == "insert":
                nl = "Insert a new airline with id 10, airline_name 'SkyJet', iata_code 'SJ', country 'USA', and fleet_size 50"
                sql = "INSERT INTO airlines (id, airline_name, iata_code, country, fleet_size) VALUES (10, 'SkyJet', 'SJ', 'USA', 50)"
            elif op == "update":
                nl = "Update the loyalty_tier of passenger with id 1 to 'Platinum'"
                sql = "UPDATE passengers SET loyalty_tier = 'Platinum' WHERE passengers.id = 1"
            else:
                nl = "Delete the booking with id 99"
                sql = "DELETE FROM bookings WHERE bookings.id = 99"

        elif schema_key == "cinema":
            if op == "select_where":
                yr = self.rng.choice([2010, 2015, 2020])
                nl = f"Find movies with release_year greater than {yr}"
                sql = f"SELECT movies.title, movies.release_year FROM movies WHERE movies.release_year > {yr}"
            elif op == "insert":
                nl = "Insert a new director with id 10, name 'Ridley Scott', nationality 'UK', and birth_year 1937"
                sql = "INSERT INTO directors (id, name, nationality, birth_year) VALUES (10, 'Ridley Scott', 'UK', 1937)"
            elif op == "update":
                nl = "Update the rating of movie with id 1 to 9.0"
                sql = "UPDATE movies SET rating = 9.0 WHERE movies.id = 1"
            else:
                nl = "Delete the screening with id 99"
                sql = "DELETE FROM screenings WHERE screenings.id = 99"

        elif schema_key == "motorsport":
            if op == "select_where":
                pts = self.rng.choice([10, 15, 20])
                nl = f"Find race_results with points greater than {pts}"
                sql = f"SELECT race_results.id, race_results.points FROM race_results WHERE race_results.points > {pts}"
            elif op == "insert":
                nl = "Insert a new circuit with id 10, circuit_name 'Spa', country 'Belgium', and lap_length_km 7.004"
                sql = "INSERT INTO circuits (id, circuit_name, country, lap_length_km) VALUES (10, 'Spa', 'Belgium', 7.004)"
            elif op == "update":
                nl = "Update the championships of team with id 1 to 7"
                sql = "UPDATE teams SET championships = 7 WHERE teams.id = 1"
            else:
                nl = "Delete the race_results with id 99"
                sql = "DELETE FROM race_results WHERE race_results.id = 99"

        else:  # enterprise_saas
            if op == "select_where":
                emp = self.rng.choice([100, 300, 500])
                nl = f"Find organizations with employee_count greater than {emp}"
                sql = f"SELECT organizations.org_name, organizations.employee_count FROM organizations WHERE organizations.employee_count > {emp}"
            elif op == "insert":
                nl = "Insert a new plan with id 10, plan_name 'Custom', monthly_price 1999.0, max_seats 1000, and sla_hours 1"
                sql = "INSERT INTO plans (id, plan_name, monthly_price, max_seats, sla_hours) VALUES (10, 'Custom', 1999.0, 1000, 1)"
            elif op == "update":
                nl = "Update the status of subscription with id 1 to 'Paused'"
                sql = "UPDATE subscriptions SET status = 'Paused' WHERE subscriptions.id = 1"
            else:
                nl = "Delete the support_ticket with id 99"
                sql = "DELETE FROM support_tickets WHERE support_tickets.id = 99"

        return nl, sql

    def generate_tier2_ddl(self, schema_key: str) -> Tuple[str, str]:
        """Tier 2: DDL: CREATE TABLE, ALTER TABLE ADD/DROP COLUMN, DROP TABLE, TRUNCATE."""
        op = self.rng.choice(["create", "alter_add", "alter_drop", "drop", "truncate"])

        if op == "create":
            tbl = self.rng.choice(["audit_logs", "temp_metrics", "archived_records"])
            nl = f"Create table {tbl} with column id as integer primary key and event_name as varchar"
            sql = f"CREATE TABLE {tbl} (id INT PRIMARY KEY, event_name VARCHAR(255))"
        elif op == "alter_add":
            if schema_key == "hr":
                nl = "Alter table employees and add column email as varchar"
                sql = "ALTER TABLE employees ADD COLUMN email VARCHAR(255)"
            elif schema_key == "ecommerce":
                nl = "Alter table customers and add column phone as varchar"
                sql = "ALTER TABLE customers ADD COLUMN phone VARCHAR(255)"
            elif schema_key == "banking":
                nl = "Alter table accounts and add column status as varchar"
                sql = "ALTER TABLE accounts ADD COLUMN status VARCHAR(255)"
            else:
                nl = "Alter table patients and add column blood_group as varchar"
                sql = "ALTER TABLE patients ADD COLUMN blood_group VARCHAR(255)"
        elif op == "alter_drop":
            nl = "Alter table departments and drop column budget"
            sql = "ALTER TABLE departments DROP COLUMN budget"
        elif op == "drop":
            tbl = self.rng.choice(["temp_metrics", "audit_logs", "backup_table"])
            nl = f"Drop table {tbl}"
            sql = f"DROP TABLE {tbl}"
        else:
            tbl = self.rng.choice(["audit_logs", "transactions", "reviews"])
            nl = f"Truncate table {tbl}"
            sql = f"TRUNCATE TABLE {tbl}"

        return nl, sql

    def generate_tier3_intermediate(self, schema_key: str) -> Tuple[str, str]:
        """Tier 3: Multi-table JOIN (INNER, LEFT) + GROUP BY + HAVING + ORDER BY + LIMIT."""
        pattern_choice = self.rng.choice([1, 2, 3, 4])

        if schema_key == "hr":
            if pattern_choice == 1:
                nl = "Total employees in each department"
                sql = "SELECT departments.dept_name, COUNT(employees.id) FROM employees INNER JOIN departments ON employees.dept_id = departments.id GROUP BY departments.dept_name"
            elif pattern_choice == 2:
                min_cnt = self.rng.choice([2, 5, 10])
                nl = f"Find department name and average salary for departments with more than {min_cnt} employees ordered by average salary descending limit 5"
                sql = f"SELECT departments.dept_name, AVG(employees.salary) FROM employees INNER JOIN departments ON employees.dept_id = departments.id GROUP BY departments.dept_name HAVING COUNT(employees.id) > {min_cnt} ORDER BY AVG(employees.salary) DESC LIMIT 5"
            elif pattern_choice == 3:
                cnt = self.rng.choice([3, 5, 8])
                nl = f"Departments with more than {cnt} employees"
                sql = f"SELECT departments.dept_name FROM employees INNER JOIN departments ON employees.dept_id = departments.id GROUP BY departments.dept_name HAVING COUNT(employees.id) > {cnt}"
            else:
                budget = self.rng.choice([500000, 1000000, 2000000])
                nl = f"Find employee name and department name for departments with budget greater than {budget}"
                sql = f"SELECT employees.name, departments.dept_name FROM employees INNER JOIN departments ON employees.dept_id = departments.id WHERE departments.budget > {budget}"

        elif schema_key == "ecommerce":
            if pattern_choice == 1:
                nl = "Total orders for each customer"
                sql = "SELECT customers.name, COUNT(orders.id) FROM orders INNER JOIN customers ON orders.customer_id = customers.id GROUP BY customers.name"
            elif pattern_choice == 2:
                cnt = self.rng.choice([1, 2, 3])
                nl = f"Customers with more than {cnt} orders"
                sql = f"SELECT customers.name FROM orders INNER JOIN customers ON orders.customer_id = customers.id GROUP BY customers.name HAVING COUNT(orders.id) > {cnt}"
            elif pattern_choice == 3:
                amt = self.rng.choice([500, 1000, 2500])
                nl = f"Find customer name and sum of total amount of their orders grouped by customer name having sum of total amount greater than {amt} order by customer name ascending"
                sql = f"SELECT customers.name, SUM(orders.total_amount) FROM orders INNER JOIN customers ON orders.customer_id = customers.id GROUP BY customers.name HAVING SUM(orders.total_amount) > {amt} ORDER BY customers.name ASC"
            else:
                qty = self.rng.choice([5, 10, 20])
                nl = f"Products ordered more than {qty} times"
                sql = f"SELECT products.product_name FROM order_items INNER JOIN products ON order_items.product_id = products.id GROUP BY products.product_name HAVING COUNT(order_items.id) > {qty}"

        elif schema_key == "university":
            if pattern_choice == 1:
                nl = "Total enrollments in each department"
                sql = "SELECT departments.dept_name, COUNT(enrollments.id) FROM departments INNER JOIN courses ON departments.id = courses.dept_id INNER JOIN enrollments ON courses.id = enrollments.course_id GROUP BY departments.dept_name"
            elif pattern_choice == 2:
                cnt = self.rng.choice([1, 2, 3])
                nl = f"Students enrolled in more than {cnt} courses"
                sql = f"SELECT students.name FROM students INNER JOIN enrollments ON students.id = enrollments.student_id GROUP BY students.name HAVING COUNT(enrollments.course_id) > {cnt}"
            elif pattern_choice == 3:
                nl = "Find course title and count of enrolled students for each course having count of students greater than 20"
                sql = "SELECT courses.title, COUNT(enrollments.student_id) FROM enrollments INNER JOIN courses ON enrollments.course_id = courses.id GROUP BY courses.title HAVING COUNT(enrollments.student_id) > 20"
            else:
                sal = self.rng.choice([70000, 80000, 90000])
                nl = f"Find instructors and their department name with salary greater than {sal}"
                sql = f"SELECT instructors.name, departments.dept_name FROM instructors INNER JOIN departments ON instructors.dept_id = departments.id WHERE instructors.salary > {sal}"

        elif schema_key == "banking":
            if pattern_choice == 1:
                nl = "Total accounts in each branch"
                sql = "SELECT branches.branch_name, COUNT(accounts.id) FROM accounts INNER JOIN branches ON accounts.branch_id = branches.id GROUP BY branches.branch_name"
            elif pattern_choice == 2:
                cnt = self.rng.choice([10, 25, 50])
                nl = f"Find branch name and count of accounts grouped by branch name having count of accounts greater than {cnt}"
                sql = f"SELECT branches.branch_name, COUNT(accounts.id) FROM accounts INNER JOIN branches ON accounts.branch_id = branches.id GROUP BY branches.branch_name HAVING COUNT(accounts.id) > {cnt}"
            elif pattern_choice == 3:
                nl = "Total transaction amount for each account"
                sql = "SELECT accounts.id, SUM(transactions.amount) FROM transactions INNER JOIN accounts ON transactions.account_id = accounts.id GROUP BY accounts.id"
            else:
                amt = self.rng.choice([10000, 25000, 50000])
                nl = f"Find customer id and loan_amount for loans greater than {amt}"
                sql = f"SELECT loans.customer_id, loans.loan_amount FROM loans WHERE loans.loan_amount > {amt}"

        elif schema_key == "healthcare":
            if pattern_choice == 1:
                nl = "Total appointments for each doctor"
                sql = "SELECT doctors.name, COUNT(appointments.id) FROM appointments INNER JOIN doctors ON appointments.doctor_id = doctors.id GROUP BY doctors.name"
            elif pattern_choice == 2:
                cnt = self.rng.choice([2, 5, 10])
                nl = f"Doctors with more than {cnt} appointments"
                sql = f"SELECT doctors.name FROM appointments INNER JOIN doctors ON appointments.doctor_id = doctors.id GROUP BY doctors.name HAVING COUNT(appointments.id) > {cnt}"
            elif pattern_choice == 3:
                nl = "Find doctor name and count of appointments grouped by doctor name having count of appointments greater than 10"
                sql = "SELECT doctors.name, COUNT(appointments.id) FROM appointments INNER JOIN doctors ON appointments.doctor_id = doctors.id GROUP BY doctors.name HAVING COUNT(appointments.id) > 10"
            else:
                age = self.rng.choice([40, 50, 60])
                nl = f"Find patient name and appt_date for patients with age greater than {age}"
                sql = f"SELECT patients.name, appointments.appt_date FROM patients INNER JOIN appointments ON patients.id = appointments.patient_id WHERE patients.age > {age}"

        elif schema_key == "airlines":
            if pattern_choice == 1:
                nl = "Total flights for each airline"
                sql = "SELECT airlines.airline_name, COUNT(flights.id) FROM flights INNER JOIN airlines ON flights.airline_id = airlines.id GROUP BY airlines.airline_name"
            elif pattern_choice == 2:
                nl = "Find airlines with more than 1 flight"
                sql = "SELECT airlines.airline_name FROM flights INNER JOIN airlines ON flights.airline_id = airlines.id GROUP BY airlines.airline_name HAVING COUNT(flights.id) > 1"
            elif pattern_choice == 3:
                nl = "Find passenger full_name and total paid across bookings"
                sql = "SELECT passengers.full_name, SUM(bookings.total_paid) FROM bookings INNER JOIN passengers ON bookings.passenger_id = passengers.id GROUP BY passengers.full_name"
            else:
                nl = "Find flight_no and airline_name for flights with distance_miles greater than 1000"
                sql = "SELECT flights.flight_no, airlines.airline_name FROM flights INNER JOIN airlines ON flights.airline_id = airlines.id WHERE flights.distance_miles > 1000"

        elif schema_key == "cinema":
            if pattern_choice == 1:
                nl = "Total movies for each director"
                sql = "SELECT directors.name, COUNT(movies.id) FROM movies INNER JOIN directors ON movies.director_id = directors.id GROUP BY directors.name"
            elif pattern_choice == 2:
                nl = "Find directors with more than 1 movie"
                sql = "SELECT directors.name FROM movies INNER JOIN directors ON movies.director_id = directors.id GROUP BY directors.name HAVING COUNT(movies.id) > 1"
            elif pattern_choice == 3:
                nl = "Find movie title and total tickets sold"
                sql = "SELECT movies.title, SUM(screenings.tickets_sold) FROM screenings INNER JOIN movies ON screenings.movie_id = movies.id GROUP BY movies.title"
            else:
                nl = "Find movie title and director name with rating greater than 8"
                sql = "SELECT movies.title, directors.name FROM movies INNER JOIN directors ON movies.director_id = directors.id WHERE movies.rating > 8"

        elif schema_key == "motorsport":
            if pattern_choice == 1:
                nl = "Total drivers in each team"
                sql = "SELECT teams.team_name, COUNT(drivers.id) FROM drivers INNER JOIN teams ON drivers.team_id = teams.id GROUP BY teams.team_name"
            elif pattern_choice == 2:
                nl = "Find drivers with total points greater than 20"
                sql = "SELECT drivers.name, SUM(race_results.points) FROM race_results INNER JOIN drivers ON race_results.driver_id = drivers.id GROUP BY drivers.name HAVING SUM(race_results.points) > 20"
            elif pattern_choice == 3:
                nl = "Find race_name and circuit_name for each race"
                sql = "SELECT races.race_name, circuits.circuit_name FROM races INNER JOIN circuits ON races.circuit_id = circuits.id"
            else:
                nl = "Find driver name and team_name with salary greater than 20000000"
                sql = "SELECT drivers.name, teams.team_name FROM drivers INNER JOIN teams ON drivers.team_id = teams.id WHERE drivers.salary > 20000000"

        else:  # enterprise_saas
            if pattern_choice == 1:
                nl = "Total users in each organization"
                sql = "SELECT organizations.org_name, COUNT(users.id) FROM users INNER JOIN organizations ON users.org_id = organizations.id GROUP BY organizations.org_name"
            elif pattern_choice == 2:
                nl = "Find organizations with more than 1 support ticket"
                sql = "SELECT organizations.org_name FROM support_tickets INNER JOIN organizations ON support_tickets.org_id = organizations.id GROUP BY organizations.org_name HAVING COUNT(support_tickets.id) > 1"
            elif pattern_choice == 3:
                nl = "Find org_name and plan_name for each subscription"
                sql = "SELECT organizations.org_name, plans.plan_name FROM subscriptions INNER JOIN organizations ON subscriptions.org_id = organizations.id INNER JOIN plans ON subscriptions.plan_id = plans.id"
            else:
                nl = "Find support ticket id and org_name for organizations with employee_count greater than 200"
                sql = "SELECT support_tickets.id, organizations.org_name FROM support_tickets INNER JOIN organizations ON support_tickets.org_id = organizations.id WHERE organizations.employee_count > 200"

        return nl, sql

    def generate_tier4_advanced(self, schema_key: str) -> Tuple[str, str]:
        """Tier 4: CTE (WITH), nested subquery (WHERE IN), UNION, CASE WHEN."""
        op = self.rng.choice(["cte", "subquery_in", "union", "case_when"])

        if op == "cte":
            if schema_key == "hr":
                nl = "With high_earners as employees with salary greater than 80000, select their name and salary"
                sql = "WITH high_earners AS (SELECT employees.name, employees.salary FROM employees WHERE employees.salary > 80000) SELECT high_earners.name, high_earners.salary FROM high_earners"
            else:
                nl = "With vip_customers as customers with country equal to 'USA', select their name and email"
                sql = "WITH vip_customers AS (SELECT customers.name, customers.email FROM customers WHERE customers.country = 'USA') SELECT vip_customers.name, vip_customers.email FROM vip_customers"
        elif op == "subquery_in":
            if schema_key == "university":
                nl = "Find student name for students who are in departments with building equal to 'Turing Hall'"
                sql = "SELECT students.name FROM students WHERE students.dept_id IN (SELECT departments.id FROM departments WHERE departments.building = 'Turing Hall')"
            else:
                nl = "Find employee name for employees who are in departments with budget greater than 1000000"
                sql = "SELECT employees.name FROM employees WHERE employees.dept_id IN (SELECT departments.id FROM departments WHERE departments.budget > 1000000)"
        elif op == "union":
            nl = "Select id from employees union select id from departments"
            sql = "SELECT employees.id FROM employees UNION SELECT departments.id FROM departments"
        else:
            if schema_key == "ecommerce":
                nl = "Select product name and category tier based on price greater than 100 as 'Premium' else 'Standard'"
                sql = "SELECT products.product_name, CASE WHEN products.price > 100 THEN 'Premium' ELSE 'Standard' END FROM products"
            else:
                nl = "Select employee name and salary level based on salary greater than 70000 as 'High' else 'Standard'"
                sql = "SELECT employees.name, CASE WHEN employees.salary > 70000 THEN 'High' ELSE 'Standard' END FROM employees"

        return nl, sql

    def generate_tier5_window_and_txn(self, schema_key: str) -> Tuple[str, str]:
        """Tier 5: Window functions (ROW_NUMBER, RANK, DENSE_RANK) and Transactions (BEGIN, COMMIT, ROLLBACK)."""
        op = self.rng.choice(["row_number", "rank", "dense_rank", "begin", "commit", "rollback"])

        if op == "row_number":
            if schema_key == "hr":
                nl = "Select employee name and row number partitioned by dept_id ordered by salary descending"
                sql = "SELECT employees.name, ROW_NUMBER() OVER (PARTITION BY employees.dept_id ORDER BY employees.salary DESC) FROM employees"
            else:
                nl = "Select product name and row number partitioned by price ordered by price descending"
                sql = "SELECT products.product_name, ROW_NUMBER() OVER (PARTITION BY products.price ORDER BY products.price DESC) FROM products"
        elif op == "rank":
            nl = "Select employee id and rank partitioned by dept_id ordered by salary descending"
            sql = "SELECT employees.id, RANK() OVER (PARTITION BY employees.dept_id ORDER BY employees.salary DESC) FROM employees"
        elif op == "dense_rank":
            nl = "Select employee id and dense rank partitioned by dept_id ordered by salary descending"
            sql = "SELECT employees.id, DENSE_RANK() OVER (PARTITION BY employees.dept_id ORDER BY employees.salary DESC) FROM employees"
        elif op == "begin":
            nl = "Begin transaction"
            sql = "BEGIN"
        elif op == "commit":
            nl = "Commit transaction"
            sql = "COMMIT"
        else:
            nl = "Rollback transaction"
            sql = "ROLLBACK"

        return nl, sql

    def generate_dataset(self, num_samples: int = 500) -> List[Dict[str, Any]]:
        """Generates a balanced dataset across all 5 tiers and schemas."""
        samples: List[Dict[str, Any]] = []
        schema_keys = list(self.schemas.keys())
        tiers = [1, 2, 3, 4, 5]

        for i in range(num_samples):
            tier = tiers[i % len(tiers)]
            s_key = schema_keys[i % len(schema_keys)]

            if tier == 1:
                nl, sql = self.generate_tier1_dml(s_key)
            elif tier == 2:
                nl, sql = self.generate_tier2_ddl(s_key)
            elif tier == 3:
                nl, sql = self.generate_tier3_intermediate(s_key)
            elif tier == 4:
                nl, sql = self.generate_tier4_advanced(s_key)
            else:
                nl, sql = self.generate_tier5_window_and_txn(s_key)

            samples.append({
                "id": i,
                "tier": tier,
                "db_id": s_key,
                "schema": self.schemas[s_key],
                "question": nl,
                "query": sql
            })

        return samples


# ==============================================================================
# SPIDER & WIKISQL LOADER ADAPTERS
# ==============================================================================

def load_spider_format(filepath: str, tables_filepath: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Loads Spider JSON dataset and adapts to standard (question, schema, query) format.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        spider_data = json.load(f)

    db_tables: Dict[str, Any] = {}
    if tables_filepath:
        with open(tables_filepath, "r", encoding="utf-8") as f:
            t_data = json.load(f)
            for db in t_data:
                db_id = db["db_id"]
                table_names = db["table_names_original"]
                col_names = db["column_names_original"]
                col_types = db.get("column_types", ["text"] * len(col_names))
                tables_dict: Dict[str, Any] = {t: {"columns": []} for t in table_names}
                for idx, (t_idx, c_name) in enumerate(col_names):
                    if 0 <= t_idx < len(table_names):
                        t_name = table_names[t_idx]
                        c_type = col_types[idx].upper() if idx < len(col_types) else "VARCHAR(100)"
                        tables_dict[t_name]["columns"].append((c_name, c_type))
                db_tables[db_id] = {
                    "db_id": db_id,
                    "tables": tables_dict,
                    "foreign_keys": {}
                }

    adapted: List[Dict[str, Any]] = []
    for item in spider_data:
        db_id = item.get("db_id", "default")
        schema = db_tables.get(db_id, SCHEMAS.get("hr"))
        adapted.append({
            "question": item.get("question", ""),
            "query": item.get("query", ""),
            "db_id": db_id,
            "schema": schema
        })
    return adapted


def load_wikisql_format(filepath: str) -> List[Dict[str, Any]]:
    """Loads WikiSQL JSONL dataset and adapts to standard (question, schema, query) format."""
    adapted: List[Dict[str, Any]] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            question = item.get("question", "")
            sql_dict = item.get("sql", {})
            sel_col = sql_dict.get("sel", 0)
            table_id = item.get("table_id", "table_1")
            query = f"SELECT col_{sel_col} FROM {table_id}"
            schema = {
                "db_id": table_id,
                "tables": {table_id: {"columns": [(f"col_{i}", "VARCHAR(100)") for i in range(10)]}},
                "foreign_keys": {}
            }
            adapted.append({
                "question": question,
                "query": query,
                "db_id": table_id,
                "schema": schema
            })
    return adapted
