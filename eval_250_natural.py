"""
eval_250_natural.py: 250-Sample Natural-English Text-to-SQL Benchmark
(50 Easy | 100 Difficult | 100 Extreme Difficult) across all 9 built-in SQLite domains.

Usage:
    python eval_250_natural.py --validate   # Check counts, duplicates, and all 250 gold queries
    python eval_250_natural.py              # Run full 250-sample exact-execution benchmark
"""

import argparse
import datetime
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import sqlglot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from database import execute_query, get_all_schemas, get_populated_database
from inference import detect_best_database
from qwen_helper import verify_ollama_ready
from test_suite import compare_execution_results, load_model_and_vocab


# ==============================================================================
# 50 EASY NATURAL-ENGLISH SAMPLES (NE001 - NE050)
# ==============================================================================
EASY_CASES: List[Dict[str, Any]] = [
    # HR (6)
    {"id": "NE001", "tier": "Easy", "cat": "Basic Filter", "db": "hr", "q": "Who in the company makes more than ninety thousand dollars?", "gold": "SELECT name, salary FROM employees WHERE salary > 90000"},
    {"id": "NE002", "tier": "Easy", "cat": "Date Filter", "db": "hr", "q": "Which staff members joined before 2020?", "gold": "SELECT name, hire_date FROM employees WHERE hire_date < '2020-01-01'"},
    {"id": "NE003", "tier": "Easy", "cat": "Order & Limit", "db": "hr", "order": True, "q": "Show me the four youngest employees in the company", "gold": "SELECT name, age FROM employees ORDER BY age ASC LIMIT 4"},
    {"id": "NE004", "tier": "Easy", "cat": "Range Filter", "db": "hr", "q": "List employees aged between 28 and 35", "gold": "SELECT name, age FROM employees WHERE age BETWEEN 28 AND 35"},
    {"id": "NE005", "tier": "Easy", "cat": "Scalar Agg", "db": "hr", "q": "How many departments are there in total?", "gold": "SELECT COUNT(*) FROM departments"},
    {"id": "NE006", "tier": "Easy", "cat": "LIKE Filter", "db": "hr", "q": "Find job roles with Manager in the title", "gold": "SELECT title FROM jobs WHERE title LIKE '%Manager%'"},

    # ECOMMERCE (6)
    {"id": "NE007", "tier": "Easy", "cat": "Basic Filter", "db": "ecommerce", "q": "Which customers are based in the USA?", "gold": "SELECT name FROM customers WHERE country = 'USA'"},
    {"id": "NE008", "tier": "Easy", "cat": "Order & Limit", "db": "ecommerce", "order": True, "q": "Give me the three cheapest products we sell", "gold": "SELECT product_name, price FROM products ORDER BY price ASC LIMIT 3"},
    {"id": "NE009", "tier": "Easy", "cat": "Basic Filter", "db": "ecommerce", "q": "Which products currently have under 50 units in stock?", "gold": "SELECT product_name, stock_qty FROM products WHERE stock_qty < 50"},
    {"id": "NE010", "tier": "Easy", "cat": "Scalar Agg", "db": "ecommerce", "q": "What is the total revenue from orders that were delivered?", "gold": "SELECT SUM(total_amount) FROM orders WHERE status = 'Delivered'"},
    {"id": "NE011", "tier": "Easy", "cat": "LIKE Filter", "db": "ecommerce", "q": "Show products whose name starts with USB", "gold": "SELECT product_name FROM products WHERE product_name LIKE 'USB%'"},
    {"id": "NE012", "tier": "Easy", "cat": "Simple Group", "db": "ecommerce", "strict_cols": True, "q": "Count how many orders exist for each status", "gold": "SELECT status, COUNT(*) FROM orders GROUP BY status"},

    # UNIVERSITY (6)
    {"id": "NE013", "tier": "Easy", "cat": "Basic Filter", "db": "university", "q": "Which courses are worth 3 credits?", "gold": "SELECT title FROM courses WHERE credits = 3"},
    {"id": "NE014", "tier": "Easy", "cat": "Order & Limit", "db": "university", "order": True, "q": "Who are the top two instructors earning the highest pay?", "gold": "SELECT name, salary FROM instructors ORDER BY salary DESC LIMIT 2"},
    {"id": "NE015", "tier": "Easy", "cat": "Basic Filter", "db": "university", "q": "Find students who have earned at least 100 total credits", "gold": "SELECT name, tot_credits FROM students WHERE tot_credits >= 100"},
    {"id": "NE016", "tier": "Easy", "cat": "Distinct", "db": "university", "q": "Show all unique letter grades recorded in enrollments", "gold": "SELECT DISTINCT grade FROM enrollments"},
    {"id": "NE017", "tier": "Easy", "cat": "Scalar Agg", "db": "university", "q": "What is the average pay across all instructors?", "gold": "SELECT AVG(salary) FROM instructors"},
    {"id": "NE018", "tier": "Easy", "cat": "LIKE Filter", "db": "university", "q": "Which campus buildings are named after someone whose name ends in Hall?", "gold": "SELECT dept_name, building FROM departments WHERE building LIKE '%Hall'"},

    # BANKING (6)
    {"id": "NE019", "tier": "Easy", "cat": "Basic Filter", "db": "banking", "q": "Show every savings account along with its balance", "gold": "SELECT id, balance FROM accounts WHERE account_type = 'Savings'"},
    {"id": "NE020", "tier": "Easy", "cat": "Basic Filter", "db": "banking", "q": "Which banking clients have a credit score under 750?", "gold": "SELECT name, credit_score FROM customers WHERE credit_score < 750"},
    {"id": "NE021", "tier": "Easy", "cat": "Scalar Agg", "db": "banking", "q": "How much money is held across all accounts combined?", "gold": "SELECT SUM(balance) FROM accounts"},
    {"id": "NE022", "tier": "Easy", "cat": "Basic Filter", "db": "banking", "q": "List all deposit transactions", "gold": "SELECT id, amount, txn_date FROM transactions WHERE txn_type = 'Deposit'"},
    {"id": "NE023", "tier": "Easy", "cat": "Order & Limit", "db": "banking", "order": True, "q": "Display branches from largest assets to smallest", "gold": "SELECT branch_name, assets FROM branches ORDER BY assets DESC"},
    {"id": "NE024", "tier": "Easy", "cat": "Simple Group", "db": "banking", "strict_cols": True, "q": "How many accounts are there of each account type?", "gold": "SELECT account_type, COUNT(*) FROM accounts GROUP BY account_type"},

    # HEALTHCARE (5)
    {"id": "NE025", "tier": "Easy", "cat": "Basic Filter", "db": "healthcare", "q": "Find all female patients in the hospital", "gold": "SELECT name FROM patients WHERE gender = 'Female'"},
    {"id": "NE026", "tier": "Easy", "cat": "Basic Filter", "db": "healthcare", "q": "Which doctors have Surgery in their specialty?", "gold": "SELECT name, specialty FROM doctors WHERE specialty LIKE '%Surgery%'"},
    {"id": "NE027", "tier": "Easy", "cat": "Date Filter", "db": "healthcare", "q": "Show appointments scheduled after October 10, 2023", "gold": "SELECT id, appt_date, status FROM appointments WHERE appt_date > '2023-10-10'"},
    {"id": "NE028", "tier": "Easy", "cat": "Scalar Agg", "db": "healthcare", "q": "What is the age of the oldest patient?", "gold": "SELECT MAX(age) FROM patients"},
    {"id": "NE029", "tier": "Easy", "cat": "Distinct", "db": "healthcare", "q": "List all unique appointment statuses", "gold": "SELECT DISTINCT status FROM appointments"},

    # AIRLINES (5)
    {"id": "NE030", "tier": "Easy", "cat": "Boolean Flag", "db": "airlines", "q": "Which flights were cancelled?", "gold": "SELECT flight_no FROM flights WHERE is_cancelled = 1"},
    {"id": "NE031", "tier": "Easy", "cat": "Basic Filter", "db": "airlines", "q": "Find passengers in the Gold loyalty tier", "gold": "SELECT full_name FROM passengers WHERE loyalty_tier = 'Gold'"},
    {"id": "NE032", "tier": "Easy", "cat": "Order & Limit", "db": "airlines", "order": True, "q": "Show the two longest flights by distance", "gold": "SELECT flight_no, distance_miles FROM flights ORDER BY distance_miles DESC LIMIT 2"},
    {"id": "NE033", "tier": "Easy", "cat": "Basic Filter", "db": "airlines", "q": "Which airlines operate more than 300 planes?", "gold": "SELECT airline_name, fleet_size FROM airlines WHERE fleet_size > 300"},
    {"id": "NE034", "tier": "Easy", "cat": "Simple Group", "db": "airlines", "strict_cols": True, "q": "Count bookings for each seat class", "gold": "SELECT seat_class, COUNT(*) FROM bookings GROUP BY seat_class"},

    # CINEMA (5)
    {"id": "NE035", "tier": "Easy", "cat": "Boolean Flag", "db": "cinema", "q": "Which films have not won an Oscar?", "gold": "SELECT title FROM movies WHERE oscar_won = 0"},
    {"id": "NE036", "tier": "Easy", "cat": "Range Filter", "db": "cinema", "q": "Show movies released between 2015 and 2024", "gold": "SELECT title, release_year FROM movies WHERE release_year BETWEEN 2015 AND 2024"},
    {"id": "NE037", "tier": "Easy", "cat": "Order & Limit", "db": "cinema", "order": True, "q": "List the three highest-grossing movies", "gold": "SELECT title, box_office FROM movies ORDER BY box_office DESC LIMIT 3"},
    {"id": "NE038", "tier": "Easy", "cat": "Basic Filter", "db": "cinema", "q": "Which actors were born before 1975?", "gold": "SELECT name, birth_year FROM actors WHERE birth_year < 1975"},
    {"id": "NE039", "tier": "Easy", "cat": "Scalar Agg", "db": "cinema", "q": "How many tickets were sold across all screenings?", "gold": "SELECT SUM(tickets_sold) FROM screenings"},

    # MOTORSPORT (5)
    {"id": "NE040", "tier": "Easy", "cat": "Basic Filter", "db": "motorsport", "q": "Which teams are headquartered in the UK?", "gold": "SELECT team_name FROM teams WHERE base_country = 'UK'"},
    {"id": "NE041", "tier": "Easy", "cat": "Null Filter", "db": "motorsport", "q": "Show race results that had a DNF reason recorded", "gold": "SELECT race_id, driver_id, dnf_reason FROM race_results WHERE dnf_reason IS NOT NULL"},
    {"id": "NE042", "tier": "Easy", "cat": "Order & Limit", "db": "motorsport", "order": True, "q": "Rank the four circuits from longest lap to shortest", "gold": "SELECT circuit_name, lap_length_km FROM circuits ORDER BY lap_length_km DESC"},
    {"id": "NE043", "tier": "Easy", "cat": "Scalar Agg", "db": "motorsport", "q": "How many total world championships have all teams won together?", "gold": "SELECT SUM(championships) FROM teams"},
    {"id": "NE044", "tier": "Easy", "cat": "Basic Filter", "db": "motorsport", "q": "List drivers who earn less than 30 million", "gold": "SELECT name, salary FROM drivers WHERE salary < 30000000"},

    # ENTERPRISE_SAAS (6)
    {"id": "NE045", "tier": "Easy", "cat": "Boolean Flag", "db": "enterprise_saas", "q": "Which users are currently inactive?", "gold": "SELECT name FROM users WHERE is_active = 0"},
    {"id": "NE046", "tier": "Easy", "cat": "Null Filter", "db": "enterprise_saas", "q": "List support tickets that have not yet been resolved", "gold": "SELECT id, priority, created_date FROM support_tickets WHERE is_resolved = 0"},
    {"id": "NE047", "tier": "Easy", "cat": "Null Filter", "db": "enterprise_saas", "q": "Show top-level users who do not report to any manager", "gold": "SELECT name, role FROM users WHERE manager_id IS NULL"},
    {"id": "NE048", "tier": "Easy", "cat": "Basic Filter", "db": "enterprise_saas", "q": "Which billing plans cost under 250 dollars a month?", "gold": "SELECT plan_name, monthly_price FROM plans WHERE monthly_price < 250"},
    {"id": "NE049", "tier": "Easy", "cat": "Basic Filter", "db": "enterprise_saas", "q": "Find organizations with at least 400 employees", "gold": "SELECT org_name, employee_count FROM organizations WHERE employee_count >= 400"},
    {"id": "NE050", "tier": "Easy", "cat": "Simple Group", "db": "enterprise_saas", "strict_cols": True, "q": "Count subscriptions by status", "gold": "SELECT status, COUNT(*) FROM subscriptions GROUP BY status"},
]


# ==============================================================================
# 100 DIFFICULT NATURAL-ENGLISH SAMPLES (ND001 - ND100)
# ==============================================================================
DIFFICULT_CASES: List[Dict[str, Any]] = [
    # HR (12)
    {"id": "ND001", "tier": "Difficult", "cat": "Join + Filter", "db": "hr", "q": "Which employees work in the Engineering department?", "gold": "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Engineering'"},
    {"id": "ND002", "tier": "Difficult", "cat": "Join + Group", "db": "hr", "strict_cols": True, "q": "Show each department name along with its average salary", "gold": "SELECT d.dept_name, AVG(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name"},
    {"id": "ND003", "tier": "Difficult", "cat": "Group + Having", "db": "hr", "strict_cols": True, "q": "Which departments have an average employee salary exceeding 95000?", "gold": "SELECT d.dept_name, AVG(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING AVG(e.salary) > 95000"},
    {"id": "ND004", "tier": "Difficult", "cat": "Scalar Subquery", "db": "hr", "q": "Who earns more than the company average salary?", "gold": "SELECT name, salary FROM employees WHERE salary > (SELECT AVG(salary) FROM employees)"},
    {"id": "ND005", "tier": "Difficult", "cat": "Correlated Subquery", "db": "hr", "q": "List employees paid more than the average salary in their own department", "gold": "SELECT e1.name, e1.salary FROM employees e1 WHERE e1.salary > (SELECT AVG(e2.salary) FROM employees e2 WHERE e2.dept_id = e1.dept_id)"},
    {"id": "ND006", "tier": "Difficult", "cat": "Entity Comparison", "db": "hr", "q": "Which employees earn more than Alice Johnson?", "gold": "SELECT name, salary FROM employees WHERE salary > (SELECT salary FROM employees WHERE name = 'Alice Johnson')"},
    {"id": "ND007", "tier": "Difficult", "cat": "Anti-Join", "db": "hr", "q": "Find employees who have no salary history entries recorded", "gold": "SELECT name FROM employees WHERE id NOT IN (SELECT emp_id FROM salaries WHERE emp_id IS NOT NULL)"},
    {"id": "ND008", "tier": "Difficult", "cat": "CASE Categorization", "db": "hr", "q": "Classify every employee as Senior if age is 35 or older, otherwise Junior", "gold": "SELECT name, CASE WHEN age >= 35 THEN 'Senior' ELSE 'Junior' END FROM employees"},
    {"id": "ND009", "tier": "Difficult", "cat": "Compound Precedence", "db": "hr", "q": "Find active employees in Engineering or Finance earning under 100000", "gold": "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE e.is_active = 1 AND (d.dept_name = 'Engineering' OR d.dept_name = 'Finance') AND e.salary < 100000"},
    {"id": "ND010", "tier": "Difficult", "cat": "Group + Having", "db": "hr", "q": "Which departments employ at least three people?", "gold": "SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING COUNT(e.id) >= 3"},
    {"id": "ND011", "tier": "Difficult", "cat": "Arithmetic", "db": "hr", "q": "What is the pay range width between maximum and minimum salary for each job title?", "gold": "SELECT title, max_salary - min_salary FROM jobs"},
    {"id": "ND012", "tier": "Difficult", "cat": "Join + Order", "db": "hr", "order": True, "q": "List department names ordered from highest total payroll to lowest", "gold": "SELECT d.dept_name, SUM(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name ORDER BY SUM(e.salary) DESC"},

    # ECOMMERCE (12)
    {"id": "ND013", "tier": "Difficult", "cat": "Multi-Table Join", "db": "ecommerce", "q": "Which customers bought a MacBook Pro 16?", "gold": "SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE p.product_name = 'MacBook Pro 16'"},
    {"id": "ND014", "tier": "Difficult", "cat": "Anti-Join", "db": "ecommerce", "q": "Show customers who have never placed an order", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders WHERE customer_id IS NOT NULL)"},
    {"id": "ND015", "tier": "Difficult", "cat": "Anti-Join", "db": "ecommerce", "q": "Which products have not received any customer reviews?", "gold": "SELECT product_name FROM products WHERE id NOT IN (SELECT product_id FROM reviews WHERE product_id IS NOT NULL)"},
    {"id": "ND016", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "ecommerce", "strict_cols": True, "q": "Show every customer name and their total order spending including zero for customers without orders", "gold": "SELECT c.name, COALESCE(SUM(o.total_amount), 0) FROM customers c LEFT JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name"},
    {"id": "ND017", "tier": "Difficult", "cat": "Group + Having", "db": "ecommerce", "q": "Which customers placed more than one order?", "gold": "SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name HAVING COUNT(o.id) > 1"},
    {"id": "ND018", "tier": "Difficult", "cat": "Arithmetic", "db": "ecommerce", "q": "Calculate the inventory value of each product by multiplying price by stock quantity", "gold": "SELECT product_name, price * stock_qty FROM products"},
    {"id": "ND019", "tier": "Difficult", "cat": "Set Intersect", "db": "ecommerce", "q": "Find customers who both placed an order and wrote a review", "gold": "SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id INTERSECT SELECT c.name FROM customers c JOIN reviews r ON c.id = r.customer_id"},
    {"id": "ND020", "tier": "Difficult", "cat": "Scalar Subquery", "db": "ecommerce", "q": "Which products cost more than the average product price?", "gold": "SELECT product_name, price FROM products WHERE price > (SELECT AVG(price) FROM products)"},
    {"id": "ND021", "tier": "Difficult", "cat": "Join + Group", "db": "ecommerce", "strict_cols": True, "q": "What is the total quantity sold for each product?", "gold": "SELECT p.product_name, SUM(oi.quantity) FROM products p JOIN order_items oi ON p.id = oi.product_id GROUP BY p.id, p.product_name"},
    {"id": "ND022", "tier": "Difficult", "cat": "Join + Filter", "db": "ecommerce", "q": "Which customers gave a 5-star review?", "gold": "SELECT DISTINCT c.name FROM customers c JOIN reviews r ON c.id = r.customer_id WHERE r.rating = 5"},
    {"id": "ND023", "tier": "Difficult", "cat": "Join + Order", "db": "ecommerce", "order": True, "q": "Who is the top spending customer overall?", "gold": "SELECT c.name, SUM(o.total_amount) FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name ORDER BY SUM(o.total_amount) DESC LIMIT 1"},
    {"id": "ND024", "tier": "Difficult", "cat": "De Morgan", "db": "ecommerce", "q": "Show orders that are neither Delivered nor Cancelled", "gold": "SELECT id, status FROM orders WHERE status <> 'Delivered' AND status <> 'Cancelled'"},

    # UNIVERSITY (11)
    {"id": "ND025", "tier": "Difficult", "cat": "Join + Filter", "db": "university", "q": "List students enrolled in Intro to Computer Science", "gold": "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id WHERE c.title = 'Intro to Computer Science'"},
    {"id": "ND026", "tier": "Difficult", "cat": "Anti-Join", "db": "university", "q": "Which students are not enrolled in any 4-credit course?", "gold": "SELECT name FROM students WHERE id NOT IN (SELECT e.student_id FROM enrollments e JOIN courses c ON e.course_id = c.id WHERE c.credits = 4 AND e.student_id IS NOT NULL)"},
    {"id": "ND027", "tier": "Difficult", "cat": "Join + Group", "db": "university", "strict_cols": True, "q": "Count how many instructors teach in each department", "gold": "SELECT d.dept_name, COUNT(i.id) FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name"},
    {"id": "ND028", "tier": "Difficult", "cat": "Correlated Subquery", "db": "university", "q": "Which instructors earn above the average salary for their department?", "gold": "SELECT i1.name, i1.salary FROM instructors i1 WHERE i1.salary > (SELECT AVG(i2.salary) FROM instructors i2 WHERE i2.dept_id = i1.dept_id)"},
    {"id": "ND029", "tier": "Difficult", "cat": "Join + Order", "db": "university", "order": True, "q": "Which student is taking the most courses?", "gold": "SELECT s.name, COUNT(e.course_id) FROM students s JOIN enrollments e ON s.id = e.student_id GROUP BY s.id, s.name ORDER BY COUNT(e.course_id) DESC LIMIT 1"},
    {"id": "ND030", "tier": "Difficult", "cat": "Join + Group", "db": "university", "strict_cols": True, "q": "How many enrolled students does each course have?", "gold": "SELECT c.title, COUNT(e.student_id) FROM courses c JOIN enrollments e ON c.id = e.course_id GROUP BY c.id, c.title"},
    {"id": "ND031", "tier": "Difficult", "cat": "Group + Having", "db": "university", "q": "Show departments where the average instructor pay exceeds 115000", "gold": "SELECT d.dept_name FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name HAVING AVG(i.salary) > 115000"},
    {"id": "ND032", "tier": "Difficult", "cat": "Scalar Subquery", "db": "university", "q": "Which students have accumulated more total credits than the student average?", "gold": "SELECT name, tot_credits FROM students WHERE tot_credits > (SELECT AVG(tot_credits) FROM students)"},
    {"id": "ND033", "tier": "Difficult", "cat": "Join + Filter", "db": "university", "q": "Display courses offered in Newton Complex", "gold": "SELECT c.title FROM courses c JOIN departments d ON c.dept_id = d.id WHERE d.building = 'Newton Complex'"},
    {"id": "ND034", "tier": "Difficult", "cat": "CASE Categorization", "db": "university", "q": "Label students with 100 or more credits as Senior and others as Underclassman", "gold": "SELECT name, CASE WHEN tot_credits >= 100 THEN 'Senior' ELSE 'Underclassman' END FROM students"},
    {"id": "ND035", "tier": "Difficult", "cat": "Join + Filter", "db": "university", "q": "Which students received a grade of A in any course?", "gold": "SELECT DISTINCT s.name FROM students s JOIN enrollments e ON s.id = e.student_id WHERE e.grade = 'A'"},

    # BANKING (11)
    {"id": "ND036", "tier": "Difficult", "cat": "Group + Having", "db": "banking", "q": "Find banking customers whose combined account balance is over 50000", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name HAVING SUM(a.balance) > 50000"},
    {"id": "ND037", "tier": "Difficult", "cat": "Set Intersect", "db": "banking", "q": "Which customers hold both a Savings account and a Checking account?", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id WHERE a.account_type = 'Savings' INTERSECT SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id WHERE a.account_type = 'Checking'"},
    {"id": "ND038", "tier": "Difficult", "cat": "Anti-Join", "db": "banking", "q": "List customers who have never had any transaction", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT a.customer_id FROM accounts a JOIN transactions t ON a.id = t.account_id WHERE a.customer_id IS NOT NULL)"},
    {"id": "ND039", "tier": "Difficult", "cat": "Join + Filter", "db": "banking", "q": "Who has a loan from the Downtown Chicago Branch?", "gold": "SELECT DISTINCT c.name FROM customers c JOIN loans l ON c.id = l.customer_id JOIN branches b ON l.branch_id = b.id WHERE b.branch_name = 'Downtown Chicago Branch'"},
    {"id": "ND040", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "banking", "strict_cols": True, "q": "List every branch and its total loan amount issued including zero if none", "gold": "SELECT b.branch_name, COALESCE(SUM(l.loan_amount), 0) FROM branches b LEFT JOIN loans l ON b.id = l.branch_id GROUP BY b.id, b.branch_name"},
    {"id": "ND041", "tier": "Difficult", "cat": "Multi-Table Join", "db": "banking", "q": "Show customer names alongside each of their transaction amounts and types", "gold": "SELECT c.name, t.amount, t.txn_type FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN transactions t ON a.id = t.account_id"},
    {"id": "ND042", "tier": "Difficult", "cat": "Scalar Subquery", "db": "banking", "q": "Which accounts have a higher balance than the average account balance?", "gold": "SELECT id, balance FROM accounts WHERE balance > (SELECT AVG(balance) FROM accounts)"},
    {"id": "ND043", "tier": "Difficult", "cat": "Compound Precedence", "db": "banking", "q": "Find Deposit or Transfer transactions for 2000 or more", "gold": "SELECT id, txn_type, amount FROM transactions WHERE (txn_type = 'Deposit' OR txn_type = 'Transfer') AND amount >= 2000"},
    {"id": "ND044", "tier": "Difficult", "cat": "Set Except", "db": "banking", "q": "Show customers who have bank accounts but no loans", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id EXCEPT SELECT c.name FROM customers c JOIN loans l ON c.id = l.customer_id"},
    {"id": "ND045", "tier": "Difficult", "cat": "Join + Order", "db": "banking", "order": True, "q": "Which branch holds the highest total deposits across its accounts?", "gold": "SELECT b.branch_name, SUM(a.balance) FROM branches b JOIN accounts a ON b.id = a.branch_id GROUP BY b.id, b.branch_name ORDER BY SUM(a.balance) DESC LIMIT 1"},
    {"id": "ND046", "tier": "Difficult", "cat": "Anti-Join", "db": "banking", "q": "Which branches have issued zero loans?", "gold": "SELECT branch_name FROM branches WHERE id NOT IN (SELECT branch_id FROM loans WHERE branch_id IS NOT NULL)"},

    # HEALTHCARE (10)
    {"id": "ND047", "tier": "Difficult", "cat": "Anti-Join", "db": "healthcare", "q": "Find hospital departments that currently have no doctors assigned", "gold": "SELECT dept_name FROM departments WHERE id NOT IN (SELECT dept_id FROM doctors WHERE dept_id IS NOT NULL)"},
    {"id": "ND048", "tier": "Difficult", "cat": "Multi-Table Join", "db": "healthcare", "q": "Which patients were prescribed medication by a Neurology doctor?", "gold": "SELECT DISTINCT p.name FROM patients p JOIN prescriptions pr ON p.id = pr.patient_id JOIN doctors doc ON pr.doctor_id = doc.id JOIN departments d ON doc.dept_id = d.id WHERE d.dept_name = 'Neurology'"},
    {"id": "ND049", "tier": "Difficult", "cat": "Anti-Join", "db": "healthcare", "q": "Show patients who have never booked an appointment", "gold": "SELECT name FROM patients WHERE id NOT IN (SELECT patient_id FROM appointments WHERE patient_id IS NOT NULL)"},
    {"id": "ND050", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "healthcare", "strict_cols": True, "q": "List every doctor and how many appointments they have including zero for none", "gold": "SELECT d.name, COUNT(a.id) FROM doctors d LEFT JOIN appointments a ON d.id = a.doctor_id GROUP BY d.id, d.name"},
    {"id": "ND051", "tier": "Difficult", "cat": "Group + Having", "db": "healthcare", "q": "Which doctors have written more than one prescription?", "gold": "SELECT d.name FROM doctors d JOIN prescriptions p ON d.id = p.doctor_id GROUP BY d.id, d.name HAVING COUNT(p.id) > 1"},
    {"id": "ND052", "tier": "Difficult", "cat": "Join + Filter", "db": "healthcare", "q": "Which patients have completed appointments with Dr. Meredith Grey?", "gold": "SELECT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id JOIN doctors d ON a.doctor_id = d.id WHERE d.name = 'Dr. Meredith Grey' AND a.status = 'Completed'"},
    {"id": "ND053", "tier": "Difficult", "cat": "Set Intersect", "db": "healthcare", "q": "Find patients who both had an appointment and received a prescription", "gold": "SELECT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id INTERSECT SELECT p.name FROM patients p JOIN prescriptions pr ON p.id = pr.patient_id"},
    {"id": "ND054", "tier": "Difficult", "cat": "Entity Comparison", "db": "healthcare", "q": "List patients older than Arthur Dent", "gold": "SELECT name, age FROM patients WHERE age > (SELECT age FROM patients WHERE name = 'Arthur Dent')"},
    {"id": "ND055", "tier": "Difficult", "cat": "Join + Group", "db": "healthcare", "strict_cols": True, "q": "Count how many doctors work on each hospital department", "gold": "SELECT dept.dept_name, COUNT(doc.id) FROM departments dept JOIN doctors doc ON dept.id = doc.dept_id GROUP BY dept.id, dept.dept_name"},
    {"id": "ND056", "tier": "Difficult", "cat": "CASE Categorization", "db": "healthcare", "q": "Label patients aged 50 or older as High Risk and everyone else as Standard", "gold": "SELECT name, CASE WHEN age >= 50 THEN 'High Risk' ELSE 'Standard' END FROM patients"},

    # AIRLINES (11)
    {"id": "ND057", "tier": "Difficult", "cat": "Dual-FK Join", "db": "airlines", "q": "Show flight numbers alongside their origin airport city and destination airport city", "gold": "SELECT f.flight_no, orig.city, dest.city FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id"},
    {"id": "ND058", "tier": "Difficult", "cat": "Dual-FK Set Diff", "db": "airlines", "q": "Which airports serve as flight origins but never as destinations?", "gold": "SELECT a.airport_name FROM airports a JOIN flights f ON a.id = f.origin_airport_id EXCEPT SELECT a.airport_name FROM airports a JOIN flights f ON a.id = f.dest_airport_id"},
    {"id": "ND059", "tier": "Difficult", "cat": "Anti-Join", "db": "airlines", "q": "Find airlines that currently have no flights listed", "gold": "SELECT airline_name FROM airlines WHERE id NOT IN (SELECT airline_id FROM flights WHERE airline_id IS NOT NULL)"},
    {"id": "ND060", "tier": "Difficult", "cat": "Anti-Join", "db": "airlines", "q": "Which passengers have never made a flight booking?", "gold": "SELECT full_name FROM passengers WHERE id NOT IN (SELECT passenger_id FROM bookings WHERE passenger_id IS NOT NULL)"},
    {"id": "ND061", "tier": "Difficult", "cat": "Multi-Table Join", "db": "airlines", "q": "List passengers who booked a flight operated by Delta Air Lines", "gold": "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id JOIN airlines a ON f.airline_id = a.id WHERE a.airline_name = 'Delta Air Lines'"},
    {"id": "ND062", "tier": "Difficult", "cat": "Group + Having", "db": "airlines", "q": "Which passengers have spent more than 2000 dollars in total across their bookings?", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name HAVING SUM(b.total_paid) > 2000"},
    {"id": "ND063", "tier": "Difficult", "cat": "Arithmetic", "db": "airlines", "q": "Calculate price per mile for every flight", "gold": "SELECT flight_no, ticket_price * 1.0 / distance_miles FROM flights"},
    {"id": "ND064", "tier": "Difficult", "cat": "Dual-FK Filter", "db": "airlines", "q": "Find flights departing from Frankfurt to London", "gold": "SELECT f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE orig.city = 'Frankfurt' AND dest.city = 'London'"},
    {"id": "ND065", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "airlines", "strict_cols": True, "q": "Show every passenger and their total amount paid including zero for those without bookings", "gold": "SELECT p.full_name, COALESCE(SUM(b.total_paid), 0) FROM passengers p LEFT JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name"},
    {"id": "ND066", "tier": "Difficult", "cat": "Scalar Subquery", "db": "airlines", "q": "Which passengers hold more loyalty miles than the passenger average?", "gold": "SELECT full_name, miles_balance FROM passengers WHERE miles_balance > (SELECT AVG(miles_balance) FROM passengers)"},
    {"id": "ND067", "tier": "Difficult", "cat": "Join + Group", "db": "airlines", "strict_cols": True, "q": "Compute the average ticket price per airline", "gold": "SELECT a.airline_name, AVG(f.ticket_price) FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name"},

    # CINEMA (11)
    {"id": "ND068", "tier": "Difficult", "cat": "Join + Filter", "db": "cinema", "q": "Which movies were directed by Christopher Nolan?", "gold": "SELECT m.title FROM movies m JOIN directors d ON m.director_id = d.id WHERE d.name = 'Christopher Nolan'"},
    {"id": "ND069", "tier": "Difficult", "cat": "Multi-Table Join", "db": "cinema", "q": "Find actors who appeared in Sci-Fi films", "gold": "SELECT DISTINCT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id WHERE m.genre = 'Sci-Fi'"},
    {"id": "ND070", "tier": "Difficult", "cat": "Anti-Join", "db": "cinema", "q": "Which actors are not cast in any movie?", "gold": "SELECT name FROM actors WHERE id NOT IN (SELECT actor_id FROM castings WHERE actor_id IS NOT NULL)"},
    {"id": "ND071", "tier": "Difficult", "cat": "Anti-Join", "db": "cinema", "q": "Show directors who have no movies in the database", "gold": "SELECT name FROM directors WHERE id NOT IN (SELECT director_id FROM movies WHERE director_id IS NOT NULL)"},
    {"id": "ND072", "tier": "Difficult", "cat": "Anti-Join", "db": "cinema", "q": "Which movies have had zero screenings?", "gold": "SELECT title FROM movies WHERE id NOT IN (SELECT movie_id FROM screenings WHERE movie_id IS NOT NULL)"},
    {"id": "ND073", "tier": "Difficult", "cat": "Correlated Subquery", "db": "cinema", "q": "List movies with a box office higher than the average for their genre", "gold": "SELECT m1.title, m1.box_office FROM movies m1 WHERE m1.box_office > (SELECT AVG(m2.box_office) FROM movies m2 WHERE m2.genre = m1.genre)"},
    {"id": "ND074", "tier": "Difficult", "cat": "Join + Group", "db": "cinema", "strict_cols": True, "q": "How many tickets were sold for each movie across screenings?", "gold": "SELECT m.title, SUM(s.tickets_sold) FROM movies m JOIN screenings s ON m.id = s.movie_id GROUP BY m.id, m.title"},
    {"id": "ND075", "tier": "Difficult", "cat": "Group + Having", "db": "cinema", "q": "Which actors earned more than 15 million in total casting fees?", "gold": "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id GROUP BY a.id, a.name HAVING SUM(c.fee) > 15000000"},
    {"id": "ND076", "tier": "Difficult", "cat": "Compound Precedence", "db": "cinema", "q": "Find Oscar-winning Sci-Fi or Drama films", "gold": "SELECT title FROM movies WHERE oscar_won = 1 AND (genre = 'Sci-Fi' OR genre = 'Drama')"},
    {"id": "ND077", "tier": "Difficult", "cat": "Self-Join Pairs", "db": "cinema", "q": "Find pairs of actors born in the same year with different ids", "gold": "SELECT a1.name, a2.name FROM actors a1 JOIN actors a2 ON a1.birth_year = a2.birth_year AND a1.id < a2.id"},
    {"id": "ND078", "tier": "Difficult", "cat": "Arithmetic", "db": "cinema", "q": "Calculate box office earned per minute of runtime for every movie", "gold": "SELECT title, box_office * 1.0 / duration_mins FROM movies"},

    # MOTORSPORT (11)
    {"id": "ND079", "tier": "Difficult", "cat": "Multi-Table Join", "db": "motorsport", "q": "Which drivers have won at least one race finishing first?", "gold": "SELECT DISTINCT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id WHERE rr.finish_position = 1"},
    {"id": "ND080", "tier": "Difficult", "cat": "Join + Group", "db": "motorsport", "strict_cols": True, "q": "Compute the total championship points scored by each driver", "gold": "SELECT d.name, SUM(rr.points) FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name"},
    {"id": "ND081", "tier": "Difficult", "cat": "Anti-Join", "db": "motorsport", "q": "Which drivers have not participated in any race results?", "gold": "SELECT name FROM drivers WHERE id NOT IN (SELECT driver_id FROM race_results WHERE driver_id IS NOT NULL)"},
    {"id": "ND082", "tier": "Difficult", "cat": "Multi-Table Join", "db": "motorsport", "q": "How many total points has each racing team accumulated?", "gold": "SELECT t.team_name, SUM(rr.points) FROM teams t JOIN drivers d ON t.id = d.team_id JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.id, t.team_name"},
    {"id": "ND083", "tier": "Difficult", "cat": "Arithmetic", "db": "motorsport", "q": "Calculate the total race distance in kilometers for every Grand Prix", "gold": "SELECT r.race_name, r.laps * c.lap_length_km FROM races r JOIN circuits c ON r.circuit_id = c.id"},
    {"id": "ND084", "tier": "Difficult", "cat": "Join + Filter", "db": "motorsport", "q": "Which drivers finished on the podium in Italy?", "gold": "SELECT DISTINCT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.country = 'Italy' AND rr.finish_position <= 3"},
    {"id": "ND085", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "motorsport", "strict_cols": True, "q": "List every driver and their total points including zero if they have no results", "gold": "SELECT d.name, COALESCE(SUM(rr.points), 0) FROM drivers d LEFT JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name"},
    {"id": "ND086", "tier": "Difficult", "cat": "Group + Having", "db": "motorsport", "q": "Which drivers have scored over 40 total points?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name HAVING SUM(rr.points) > 40"},
    {"id": "ND087", "tier": "Difficult", "cat": "Set Except", "db": "motorsport", "q": "Find drivers who scored points in Monza except those who finished first there", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.circuit_name = 'Monza' EXCEPT SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.circuit_name = 'Monza' AND rr.finish_position = 1"},
    {"id": "ND088", "tier": "Difficult", "cat": "Scalar Subquery", "db": "motorsport", "q": "Which drivers earn more than the average driver salary?", "gold": "SELECT name, salary FROM drivers WHERE salary > (SELECT AVG(salary) FROM drivers)"},
    {"id": "ND089", "tier": "Difficult", "cat": "Join + Filter", "db": "motorsport", "q": "Which driver won the British Grand Prix?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id WHERE r.race_name = 'British Grand Prix' AND rr.finish_position = 1"},

    # ENTERPRISE_SAAS (11)
    {"id": "ND090", "tier": "Difficult", "cat": "Self-Join Hierarchy", "db": "enterprise_saas", "q": "Show each user alongside their manager's name", "gold": "SELECT u.name, m.name FROM users u JOIN users m ON u.manager_id = m.id"},
    {"id": "ND091", "tier": "Difficult", "cat": "Left Join Self-FK", "db": "enterprise_saas", "q": "List every user and their manager's name including users without a manager", "gold": "SELECT u.name, m.name FROM users u LEFT JOIN users m ON u.manager_id = m.id"},
    {"id": "ND092", "tier": "Difficult", "cat": "Multi-Table Join", "db": "enterprise_saas", "q": "Which organizations have an Active Enterprise subscription?", "gold": "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active' AND p.plan_name = 'Enterprise'"},
    {"id": "ND093", "tier": "Difficult", "cat": "Anti-Join", "db": "enterprise_saas", "q": "Which organizations have never opened a support ticket?", "gold": "SELECT org_name FROM organizations WHERE id NOT IN (SELECT org_id FROM support_tickets WHERE org_id IS NOT NULL)"},
    {"id": "ND094", "tier": "Difficult", "cat": "Arithmetic Ratio", "db": "enterprise_saas", "q": "Calculate seat utilization percentage for each active subscription", "gold": "SELECT o.org_name, ROUND(100.0 * s.seats_used / p.max_seats, 2) FROM subscriptions s JOIN organizations o ON s.org_id = o.id JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active'"},
    {"id": "ND095", "tier": "Difficult", "cat": "Compound Precedence", "db": "enterprise_saas", "q": "Which unresolved support tickets are Medium or Low priority?", "gold": "SELECT id, priority FROM support_tickets WHERE (priority = 'Medium' OR priority = 'Low') AND is_resolved = 0"},
    {"id": "ND096", "tier": "Difficult", "cat": "Group + Having", "db": "enterprise_saas", "q": "Which users are assigned more than one support ticket?", "gold": "SELECT u.name FROM users u JOIN support_tickets st ON u.id = st.assigned_user_id GROUP BY u.id, u.name HAVING COUNT(st.id) > 1"},
    {"id": "ND097", "tier": "Difficult", "cat": "Join + Group", "db": "enterprise_saas", "strict_cols": True, "q": "Find total monthly subscription revenue per billing plan for active subscriptions", "gold": "SELECT p.plan_name, SUM(p.monthly_price) FROM plans p JOIN subscriptions s ON p.id = s.plan_id WHERE s.status = 'Active' GROUP BY p.id, p.plan_name"},
    {"id": "ND098", "tier": "Difficult", "cat": "Anti-Join", "db": "enterprise_saas", "q": "Which users have not been assigned any support tickets?", "gold": "SELECT name FROM users WHERE id NOT IN (SELECT assigned_user_id FROM support_tickets WHERE assigned_user_id IS NOT NULL)"},
    {"id": "ND099", "tier": "Difficult", "cat": "CASE Categorization", "db": "enterprise_saas", "q": "Categorize organizations with 500 or more employees as Enterprise Size and smaller ones as Mid-Market", "gold": "SELECT org_name, CASE WHEN employee_count >= 500 THEN 'Enterprise Size' ELSE 'Mid-Market' END FROM organizations"},
    {"id": "ND100", "tier": "Difficult", "cat": "Scalar Subquery", "db": "enterprise_saas", "q": "Find support tickets that took longer to resolve than the average resolution time", "gold": "SELECT id, resolution_hours FROM support_tickets WHERE resolution_hours > (SELECT AVG(resolution_hours) FROM support_tickets)"},
]


# ==============================================================================
# 100 EXTREME DIFFICULT NATURAL-ENGLISH SAMPLES (NX001 - NX100)
# ==============================================================================
EXTREME_CASES: List[Dict[str, Any]] = [
    # WINDOW FUNCTIONS & ANALYTICAL RANKING (25)
    {"id": "NX001", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "hr", "q": "Who is the single highest-paid employee in each department?", "gold": "SELECT dept_id, name, salary FROM (SELECT dept_id, name, salary, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM employees) WHERE rn = 1"},
    {"id": "NX002", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "hr", "q": "Show the top two highest earners per department", "gold": "SELECT dept_id, name, salary FROM (SELECT dept_id, name, salary, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM employees) WHERE rn <= 2"},
    {"id": "NX003", "tier": "Extreme Difficult", "cat": "Window: Running Total", "db": "hr", "order": True, "q": "Compute a running cumulative total of employee salaries in order of hire date", "gold": "SELECT name, hire_date, salary, SUM(salary) OVER (ORDER BY hire_date ASC) FROM employees ORDER BY hire_date ASC"},
    {"id": "NX004", "tier": "Extreme Difficult", "cat": "Window: Group Diff", "db": "hr", "q": "For each employee show the gap between their salary and their department average", "gold": "SELECT name, salary - AVG(salary) OVER (PARTITION BY dept_id) FROM employees"},
    {"id": "NX005", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "hr", "strict_cols": True, "q": "What percentage of total company payroll does each department represent?", "gold": "SELECT d.dept_name, ROUND(100.0 * SUM(e.salary) / SUM(SUM(e.salary)) OVER (), 2) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name"},
    {"id": "NX006", "tier": "Extreme Difficult", "cat": "Window: LAG Diff", "db": "hr", "order": True, "q": "Compare each employee salary with the previous employee salary ordered by hire date", "gold": "SELECT name, salary, LAG(salary) OVER (ORDER BY hire_date ASC) FROM employees ORDER BY hire_date ASC"},
    {"id": "NX007", "tier": "Extreme Difficult", "cat": "Window: Dense Rank", "db": "hr", "q": "Find the third-highest salary across the company using dense rank", "gold": "SELECT salary FROM (SELECT DISTINCT salary, DENSE_RANK() OVER (ORDER BY salary DESC) AS r FROM employees) WHERE r = 3"},
    {"id": "NX008", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "university", "q": "Identify the highest-paid instructor in each academic department", "gold": "SELECT dept_id, name, salary FROM (SELECT dept_id, name, salary, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM instructors) WHERE rn = 1"},
    {"id": "NX009", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "university", "order": True, "q": "Rank students within their department by total credits from highest to lowest", "gold": "SELECT name, dept_id, tot_credits, RANK() OVER (PARTITION BY dept_id ORDER BY tot_credits DESC) FROM students"},
    {"id": "NX010", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "university", "q": "For every instructor calculate their salary as a percentage of their department total", "gold": "SELECT name, ROUND(100.0 * salary / SUM(salary) OVER (PARTITION BY dept_id), 2) FROM instructors"},
    {"id": "NX011", "tier": "Extreme Difficult", "cat": "Window: Latest Per Parent", "db": "ecommerce", "q": "Get each customer's most recent order using row numbers", "gold": "SELECT customer_id, id, order_date, total_amount FROM (SELECT customer_id, id, order_date, total_amount, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY order_date DESC, id DESC) AS rn FROM orders) WHERE rn = 1"},
    {"id": "NX012", "tier": "Extreme Difficult", "cat": "Window: Cumulative", "db": "ecommerce", "order": True, "q": "Calculate cumulative order revenue over time ordered by order date", "gold": "SELECT order_date, total_amount, SUM(total_amount) OVER (ORDER BY order_date ASC, id ASC) FROM orders ORDER BY order_date ASC, id ASC"},
    {"id": "NX013", "tier": "Extreme Difficult", "cat": "Window: Running Balance", "db": "banking", "order": True, "q": "Compute the running transaction balance per account where deposits add and withdrawals subtract", "gold": "SELECT account_id, txn_date, SUM(CASE WHEN txn_type = 'Deposit' THEN amount ELSE -amount END) OVER (PARTITION BY account_id ORDER BY txn_date ASC, id ASC) FROM transactions ORDER BY account_id ASC, txn_date ASC, id ASC"},
    {"id": "NX014", "tier": "Extreme Difficult", "cat": "Window: Latest Txn", "db": "banking", "q": "Which customers had a withdrawal as their most recent transaction?", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN (SELECT account_id, txn_type, ROW_NUMBER() OVER (PARTITION BY account_id ORDER BY txn_date DESC, id DESC) AS rn FROM transactions) lt ON a.id = lt.account_id WHERE lt.rn = 1 AND lt.txn_type = 'Withdrawal'"},
    {"id": "NX015", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "banking", "order": True, "q": "Rank accounts by balance within each account type using rank", "gold": "SELECT id, account_type, balance, RANK() OVER (PARTITION BY account_type ORDER BY balance DESC) FROM accounts"},
    {"id": "NX016", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "cinema", "q": "Find the highest-rated film in each genre", "gold": "SELECT genre, title, rating FROM (SELECT genre, title, rating, ROW_NUMBER() OVER (PARTITION BY genre ORDER BY rating DESC) AS rn FROM movies) WHERE rn = 1"},
    {"id": "NX017", "tier": "Extreme Difficult", "cat": "Window: Group Avg Diff", "db": "cinema", "q": "Compare each movie rating to the average rating of its genre", "gold": "SELECT title, rating - AVG(rating) OVER (PARTITION BY genre) FROM movies"},
    {"id": "NX018", "tier": "Extreme Difficult", "cat": "Window: Running Total", "db": "cinema", "order": True, "q": "Compute running cumulative box office total ordered by release year", "gold": "SELECT title, release_year, SUM(box_office) OVER (ORDER BY release_year ASC, id ASC) FROM movies ORDER BY release_year ASC, id ASC"},
    {"id": "NX019", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "airlines", "q": "Show the highest-paid booking for each seat class", "gold": "SELECT seat_class, id, total_paid FROM (SELECT seat_class, id, total_paid, ROW_NUMBER() OVER (PARTITION BY seat_class ORDER BY total_paid DESC) AS rn FROM bookings) WHERE rn = 1"},
    {"id": "NX020", "tier": "Extreme Difficult", "cat": "Window: Dense Rank", "db": "airlines", "order": True, "q": "Rank passengers by their miles balance from highest to lowest using dense rank", "gold": "SELECT full_name, miles_balance, DENSE_RANK() OVER (ORDER BY miles_balance DESC) FROM passengers"},
    {"id": "NX021", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "motorsport", "q": "Identify the highest-paid driver on each racing team", "gold": "SELECT team_id, name, salary FROM (SELECT team_id, name, salary, ROW_NUMBER() OVER (PARTITION BY team_id ORDER BY salary DESC) AS rn FROM drivers) WHERE rn = 1"},
    {"id": "NX022", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "motorsport", "order": True, "q": "Rank drivers by total championship points scored", "gold": "SELECT d.name, SUM(rr.points), RANK() OVER (ORDER BY SUM(rr.points) DESC) FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name ORDER BY SUM(rr.points) DESC"},
    {"id": "NX023", "tier": "Extreme Difficult", "cat": "Window: LAG Diff", "db": "hr", "order": True, "q": "Find the salary change from the preceding hire for each employee ordered by hire date", "gold": "SELECT name, salary - LAG(salary) OVER (ORDER BY hire_date ASC) FROM employees ORDER BY hire_date ASC"},
    {"id": "NX024", "tier": "Extreme Difficult", "cat": "Window: Group Share", "db": "motorsport", "q": "Show each driver's salary percentage within their own team payroll", "gold": "SELECT name, ROUND(100.0 * salary / SUM(salary) OVER (PARTITION BY team_id), 2) FROM drivers"},
    {"id": "NX025", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "enterprise_saas", "q": "Show the most expensive ticket or longest resolution ticket per organization", "gold": "SELECT org_id, id, resolution_hours FROM (SELECT org_id, id, resolution_hours, ROW_NUMBER() OVER (PARTITION BY org_id ORDER BY COALESCE(resolution_hours, -1) DESC) AS rn FROM support_tickets) WHERE rn = 1"},

    # CTEs & MULTI-STEP AGGREGATIONS (20)
    {"id": "NX026", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "ecommerce", "q": "Find customers whose total spending beats the average spending per ordering customer", "gold": "WITH cust_spend AS (SELECT customer_id, SUM(total_amount) AS tot FROM orders GROUP BY customer_id) SELECT c.name, cs.tot FROM cust_spend cs JOIN customers c ON cs.customer_id = c.id WHERE cs.tot > (SELECT AVG(tot) FROM cust_spend)"},
    {"id": "NX027", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "hr", "q": "Compute each department's average salary first, then return the department with the highest average", "gold": "WITH dept_avg AS (SELECT dept_id, AVG(salary) AS avg_sal FROM employees GROUP BY dept_id) SELECT d.dept_name, da.avg_sal FROM dept_avg da JOIN departments d ON da.dept_id = d.id ORDER BY da.avg_sal DESC LIMIT 1"},
    {"id": "NX028", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "hr", "q": "First compute each department's total payroll, then list departments whose payroll is under 20 percent of their budget", "gold": "WITH payroll AS (SELECT dept_id, SUM(salary) AS tot_sal FROM employees GROUP BY dept_id) SELECT d.dept_name FROM departments d JOIN payroll p ON d.id = p.dept_id WHERE p.tot_sal < 0.2 * d.budget"},
    {"id": "NX029", "tier": "Extreme Difficult", "cat": "CTE + Ratio", "db": "ecommerce", "strict_cols": True, "q": "What percentage of all orders fall into each order status?", "gold": "SELECT status, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM orders), 2) FROM orders GROUP BY status"},
    {"id": "NX030", "tier": "Extreme Difficult", "cat": "CTE + Ratio", "db": "banking", "q": "Show customers whose total deposits exceed their total withdrawals", "gold": "WITH flows AS (SELECT a.customer_id, SUM(CASE WHEN t.txn_type = 'Deposit' THEN t.amount ELSE 0 END) AS dep, SUM(CASE WHEN t.txn_type = 'Withdrawal' THEN t.amount ELSE 0 END) AS wdr FROM accounts a JOIN transactions t ON a.id = t.account_id GROUP BY a.customer_id) SELECT c.name FROM customers c JOIN flows f ON c.id = f.customer_id WHERE f.dep > f.wdr"},
    {"id": "NX031", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "motorsport", "q": "Compare each driver's average race points against the overall average points per race and show those above average", "gold": "WITH drv_avg AS (SELECT driver_id, AVG(points) AS d_avg FROM race_results GROUP BY driver_id), overall AS (SELECT AVG(points) AS o_avg FROM race_results) SELECT d.name, da.d_avg FROM drv_avg da JOIN drivers d ON da.driver_id = d.id CROSS JOIN overall o WHERE da.d_avg > o.o_avg"},
    {"id": "NX032", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "airlines", "q": "Calculate total ticket spending per passenger and list passengers spending above the per-passenger average", "gold": "WITH pax_tot AS (SELECT passenger_id, SUM(total_paid) AS tot FROM bookings GROUP BY passenger_id), avg_tot AS (SELECT AVG(tot) AS avg_p FROM pax_tot) SELECT p.full_name, pt.tot FROM pax_tot pt JOIN passengers p ON pt.passenger_id = p.id CROSS JOIN avg_tot a WHERE pt.tot > a.avg_p"},
    {"id": "NX033", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "university", "q": "Find academic departments whose average instructor pay exceeds the overall instructor average", "gold": "WITH dept_sal AS (SELECT dept_id, AVG(salary) AS ds FROM instructors GROUP BY dept_id) SELECT d.dept_name, ds.ds FROM dept_sal ds JOIN departments d ON ds.dept_id = d.id WHERE ds.ds > (SELECT AVG(salary) FROM instructors)"},
    {"id": "NX034", "tier": "Extreme Difficult", "cat": "CTE + Order", "db": "banking", "order": True, "q": "Find the top two branches with the largest combined account balance", "gold": "WITH br_bal AS (SELECT branch_id, SUM(balance) AS tot FROM accounts GROUP BY branch_id) SELECT b.branch_name, bb.tot FROM br_bal bb JOIN branches b ON bb.branch_id = b.id ORDER BY bb.tot DESC LIMIT 2"},
    {"id": "NX035", "tier": "Extreme Difficult", "cat": "CTE + Subquery", "db": "cinema", "q": "Which directors earn a higher average rating across their films than the overall average movie rating?", "gold": "WITH dir_avg AS (SELECT director_id, AVG(rating) AS avg_r FROM movies GROUP BY director_id) SELECT d.name, da.avg_r FROM dir_avg da JOIN directors d ON da.director_id = d.id WHERE da.avg_r > (SELECT AVG(rating) FROM movies)"},
    {"id": "NX036", "tier": "Extreme Difficult", "cat": "CTE + Multi-Hop", "db": "ecommerce", "order": True, "q": "Which product is the single most popular by total units sold?", "gold": "WITH prod_qty AS (SELECT product_id, SUM(quantity) AS tot_q FROM order_items GROUP BY product_id) SELECT p.product_name, pq.tot_q FROM prod_qty pq JOIN products p ON pq.product_id = p.id ORDER BY pq.tot_q DESC LIMIT 1"},
    {"id": "NX037", "tier": "Extreme Difficult", "cat": "CTE + Subquery", "db": "hr", "q": "What is the second-highest salary among employees?", "gold": "SELECT MAX(salary) FROM employees WHERE salary < (SELECT MAX(salary) FROM employees)"},
    {"id": "NX038", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "enterprise_saas", "q": "List organizations whose active seat usage is above 80 percent of their plan seat cap", "gold": "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active' AND s.seats_used * 100.0 / p.max_seats > 80"},
    {"id": "NX039", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "cinema", "q": "First compute total casting payroll per movie, then list movies whose casting cost is under 20 million", "gold": "WITH cast_cost AS (SELECT movie_id, SUM(fee) AS tot_fee FROM castings GROUP BY movie_id) SELECT m.title, cc.tot_fee FROM cast_cost cc JOIN movies m ON cc.movie_id = m.id WHERE cc.tot_fee < 20000000"},
    {"id": "NX040", "tier": "Extreme Difficult", "cat": "CTE + Multi-Agg", "db": "healthcare", "q": "Which hospital department sees both more than one doctor and more than one appointment?", "gold": "WITH doc_cnt AS (SELECT dept_id, COUNT(*) AS dc FROM doctors GROUP BY dept_id), appt_cnt AS (SELECT d.dept_id, COUNT(a.id) AS ac FROM doctors d JOIN appointments a ON d.id = a.doctor_id GROUP BY d.dept_id) SELECT dep.dept_name FROM departments dep JOIN doc_cnt dc ON dep.id = dc.dept_id JOIN appt_cnt ac ON dep.id = ac.dept_id WHERE dc.dc > 1 AND ac.ac > 1"},
    {"id": "NX041", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "motorsport", "q": "Find racing teams whose drivers earned an average of over 15 points per race entry", "gold": "WITH team_pts AS (SELECT d.team_id, AVG(rr.points) AS avg_p FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.team_id) SELECT t.team_name, tp.avg_p FROM team_pts tp JOIN teams t ON tp.team_id = t.id WHERE tp.avg_p > 15"},
    {"id": "NX042", "tier": "Extreme Difficult", "cat": "CTE + Group", "db": "banking", "q": "Which customers maintain multiple bank accounts?", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name HAVING COUNT(DISTINCT a.branch_id) >= 1 AND COUNT(a.id) > 1"},
    {"id": "NX043", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "airlines", "q": "Find airlines whose flights have an average ticket price above the overall average across all flights", "gold": "WITH al_avg AS (SELECT airline_id, AVG(ticket_price) AS ap FROM flights GROUP BY airline_id) SELECT a.airline_name, aa.ap FROM al_avg aa JOIN airlines a ON aa.airline_id = a.id WHERE aa.ap > (SELECT AVG(ticket_price) FROM flights)"},
    {"id": "NX044", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "ecommerce", "order": True, "q": "Which product has received the most reviews?", "gold": "SELECT p.product_name, COUNT(r.id) FROM products p JOIN reviews r ON p.id = r.product_id GROUP BY p.id, p.product_name ORDER BY COUNT(r.id) DESC LIMIT 1"},
    {"id": "NX045", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "university", "order": True, "q": "Which department has the most enrolled students?", "gold": "SELECT d.dept_name, COUNT(s.id) FROM departments d JOIN students s ON d.id = s.dept_id GROUP BY d.id, d.dept_name ORDER BY COUNT(s.id) DESC LIMIT 1"},

    # RELATIONAL DIVISION & UNIVERSAL QUANTIFIERS (15)
    {"id": "NX046", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "university", "q": "Which students are enrolled in every Computer Science course?", "gold": "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id JOIN departments d ON c.dept_id = d.id WHERE d.dept_name = 'Computer Science' GROUP BY s.id, s.name HAVING COUNT(DISTINCT c.id) = (SELECT COUNT(*) FROM courses c2 JOIN departments d2 ON c2.dept_id = d2.id WHERE d2.dept_name = 'Computer Science')"},
    {"id": "NX047", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "cinema", "q": "Find actors who starred in all movies directed by Christopher Nolan", "gold": "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id JOIN directors d ON m.director_id = d.id WHERE d.name = 'Christopher Nolan' GROUP BY a.id, a.name HAVING COUNT(DISTINCT m.id) = (SELECT COUNT(*) FROM movies m2 JOIN directors d2 ON m2.director_id = d2.id WHERE d2.name = 'Christopher Nolan')"},
    {"id": "NX048", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "motorsport", "q": "Which drivers raced in every race held in Italy?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.country = 'Italy' GROUP BY d.id, d.name HAVING COUNT(DISTINCT r.id) = (SELECT COUNT(*) FROM races r2 JOIN circuits c2 ON r2.circuit_id = c2.id WHERE c2.country = 'Italy')"},
    {"id": "NX049", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "airlines", "q": "Which passengers booked every non-cancelled flight operated by Delta Air Lines?", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id JOIN airlines a ON f.airline_id = a.id WHERE a.airline_name = 'Delta Air Lines' AND f.is_cancelled = 0 GROUP BY p.id, p.full_name HAVING COUNT(DISTINCT f.id) = (SELECT COUNT(*) FROM flights f2 JOIN airlines a2 ON f2.airline_id = a2.id WHERE a2.airline_name = 'Delta Air Lines' AND f2.is_cancelled = 0)"},
    {"id": "NX050", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "airlines", "q": "Find passengers who paid at least 1000 dollars on every single booking they made", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name HAVING MIN(b.total_paid) >= 1000"},
    {"id": "NX051", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "airlines", "q": "Which passengers never exceeded 1200 dollars on any of their bookings?", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name HAVING MAX(b.total_paid) <= 1200"},
    {"id": "NX052", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "ecommerce", "q": "Which customers rated every product they reviewed at least 4 stars?", "gold": "SELECT c.name FROM customers c JOIN reviews r ON c.id = r.customer_id GROUP BY c.id, c.name HAVING MIN(r.rating) >= 4"},
    {"id": "NX053", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "motorsport", "q": "Show drivers who finished inside the top 6 in every race they entered", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name HAVING MAX(rr.finish_position) <= 6"},
    {"id": "NX054", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "hr", "q": "Which departments have every single employee earning at least 70000?", "gold": "SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.dept_name HAVING MIN(e.salary) >= 70000"},
    {"id": "NX055", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "university", "q": "Find departments where no instructor makes less than 100000", "gold": "SELECT d.dept_name FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.id, d.dept_name HAVING MIN(i.salary) >= 100000"},
    {"id": "NX056", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "enterprise_saas", "q": "Which users resolved every single support ticket assigned to them?", "gold": "SELECT u.name FROM users u JOIN support_tickets st ON u.id = st.assigned_user_id GROUP BY u.id, u.name HAVING MIN(st.is_resolved) = 1"},
    {"id": "NX057", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "cinema", "q": "Which directors have won an Oscar for every movie they directed?", "gold": "SELECT d.name FROM directors d JOIN movies m ON d.id = m.director_id GROUP BY d.id, d.name HAVING MIN(m.oscar_won) = 1"},
    {"id": "NX058", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "ecommerce", "q": "Find products more expensive than every other accessory priced under 200", "gold": "SELECT product_name, price FROM products WHERE price > (SELECT MAX(price) FROM products WHERE price < 200)"},
    {"id": "NX059", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "banking", "q": "Show customers whose every account holds more than 10000", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name HAVING MIN(a.balance) > 10000"},
    {"id": "NX060", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "airlines", "q": "Which airlines never cancelled any of their flights?", "gold": "SELECT a.airline_name FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name HAVING MAX(f.is_cancelled) = 0"},

    # TEMPORAL GROUPING, CONDITIONAL PIVOTS & STRING PARSING (20)
    {"id": "NX061", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "banking", "strict_cols": True, "order": True, "q": "Give me the month-by-month total transaction amount", "gold": "SELECT strftime('%Y-%m', txn_date) AS ym, SUM(amount) FROM transactions GROUP BY ym ORDER BY ym ASC"},
    {"id": "NX062", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "airlines", "strict_cols": True, "order": True, "q": "How much booking revenue was earned in each month?", "gold": "SELECT strftime('%Y-%m', booking_date) AS ym, SUM(total_paid) FROM bookings GROUP BY ym ORDER BY ym ASC"},
    {"id": "NX063", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "hr", "strict_cols": True, "order": True, "q": "Count how many employees were hired in each year", "gold": "SELECT strftime('%Y', hire_date) AS yr, COUNT(*) FROM employees GROUP BY yr ORDER BY yr ASC"},
    {"id": "NX064", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "ecommerce", "q": "Show total order revenue during October 2023", "gold": "SELECT SUM(total_amount) FROM orders WHERE strftime('%Y-%m', order_date) = '2023-10'"},
    {"id": "NX065", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "airlines", "strict_cols": True, "q": "For each airline show how many flights operated normally versus how many were cancelled", "gold": "SELECT a.airline_name, SUM(CASE WHEN f.is_cancelled = 0 THEN 1 ELSE 0 END), SUM(CASE WHEN f.is_cancelled = 1 THEN 1 ELSE 0 END) FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name"},
    {"id": "NX066", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "hr", "strict_cols": True, "q": "For every department count how many employees earn 80000 or more versus under 80000", "gold": "SELECT d.dept_name, SUM(CASE WHEN e.salary >= 80000 THEN 1 ELSE 0 END), SUM(CASE WHEN e.salary < 80000 THEN 1 ELSE 0 END) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.dept_name"},
    {"id": "NX067", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "enterprise_saas", "strict_cols": True, "q": "Count resolved versus open support tickets per organization", "gold": "SELECT o.org_name, SUM(CASE WHEN st.is_resolved = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN st.is_resolved = 0 THEN 1 ELSE 0 END) FROM organizations o JOIN support_tickets st ON o.id = st.org_id GROUP BY o.id, o.org_name"},
    {"id": "NX068", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "banking", "strict_cols": True, "q": "Count deposits versus withdrawals per account", "gold": "SELECT account_id, SUM(CASE WHEN txn_type = 'Deposit' THEN 1 ELSE 0 END), SUM(CASE WHEN txn_type = 'Withdrawal' THEN 1 ELSE 0 END) FROM transactions GROUP BY account_id"},
    {"id": "NX069", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "cinema", "strict_cols": True, "q": "Count Oscar winners versus non-winners by film genre", "gold": "SELECT genre, SUM(CASE WHEN oscar_won = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN oscar_won = 0 THEN 1 ELSE 0 END) FROM movies GROUP BY genre"},
    {"id": "NX070", "tier": "Extreme Difficult", "cat": "Ratio Calculation", "db": "enterprise_saas", "q": "What percentage of support tickets are currently resolved rounded to 2 decimals?", "gold": "SELECT ROUND(100.0 * SUM(CASE WHEN is_resolved = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM support_tickets"},
    {"id": "NX071", "tier": "Extreme Difficult", "cat": "Ratio Calculation", "db": "healthcare", "q": "What percentage of appointments are already completed rounded to 2 decimals?", "gold": "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'Completed' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM appointments"},
    {"id": "NX072", "tier": "Extreme Difficult", "cat": "String Parsing", "db": "hr", "q": "Extract just the first name of every employee", "gold": "SELECT SUBSTR(name, 1, INSTR(name, ' ') - 1) FROM employees"},
    {"id": "NX073", "tier": "Extreme Difficult", "cat": "String Parsing", "db": "ecommerce", "q": "Extract the domain name after the @ sign from each customer's email", "gold": "SELECT name, SUBSTR(email, INSTR(email, '@') + 1) FROM customers"},
    {"id": "NX074", "tier": "Extreme Difficult", "cat": "String Length", "db": "cinema", "order": True, "q": "Which movie has the longest title?", "gold": "SELECT title FROM movies ORDER BY LENGTH(title) DESC LIMIT 1"},
    {"id": "NX075", "tier": "Extreme Difficult", "cat": "String Words", "db": "ecommerce", "q": "Show product reviews whose comment contains more than five words", "gold": "SELECT comment FROM reviews WHERE LENGTH(comment) - LENGTH(REPLACE(comment, ' ', '')) + 1 > 5"},
    {"id": "NX076", "tier": "Extreme Difficult", "cat": "String Digits", "db": "ecommerce", "q": "Which product names include a numeric digit?", "gold": "SELECT product_name FROM products WHERE product_name GLOB '*[0-9]*'"},
    {"id": "NX077", "tier": "Extreme Difficult", "cat": "Math Modulo", "db": "university", "q": "List courses whose course ID is an odd number", "gold": "SELECT id, title FROM courses WHERE id % 2 = 1"},
    {"id": "NX078", "tier": "Extreme Difficult", "cat": "Math Spread", "db": "hr", "strict_cols": True, "q": "Show the gap between highest and lowest salary within each department", "gold": "SELECT d.dept_name, MAX(e.salary) - MIN(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.dept_name"},
    {"id": "NX079", "tier": "Extreme Difficult", "cat": "String Parsing", "db": "banking", "q": "Which branch names are longer than 20 characters?", "gold": "SELECT branch_name FROM branches WHERE LENGTH(branch_name) > 20"},
    {"id": "NX080", "tier": "Extreme Difficult", "cat": "Date Decade", "db": "cinema", "q": "How many actors were born in the 1970s?", "gold": "SELECT COUNT(*) FROM actors WHERE birth_year BETWEEN 1970 AND 1979"},

    # MULTI-HOP CORRELATED, ADVERSARIAL NEGATION, AUTO-ROUTING & HARD LOGIC (20)
    {"id": "NX081", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "motorsport", "q": "Which Formula 1 drivers scored points in more than one race?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name HAVING COUNT(DISTINCT rr.race_id) > 1"},
    {"id": "NX082", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "banking", "q": "Find banking clients who hold a loan greater than their checking account balance", "gold": "SELECT DISTINCT c.name FROM customers c JOIN loans l ON c.id = l.customer_id JOIN accounts a ON c.id = a.customer_id WHERE a.account_type = 'Checking' AND l.loan_amount > a.balance"},
    {"id": "NX083", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "healthcare", "q": "Show patients who had both an appointment and a prescription from the same doctor", "gold": "SELECT DISTINCT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id JOIN prescriptions pr ON p.id = pr.patient_id AND a.doctor_id = pr.doctor_id"},
    {"id": "NX084", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "airlines", "q": "Which passengers booked Business or First class seats on flights longer than 3000 miles?", "gold": "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id WHERE (b.seat_class = 'Business' OR b.seat_class = 'First') AND f.distance_miles > 3000"},
    {"id": "NX085", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "enterprise_saas", "q": "Find organizations using more seats than their user count in the database", "gold": "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id LEFT JOIN users u ON o.id = u.org_id GROUP BY o.id, o.org_name, s.seats_used HAVING s.seats_used > COUNT(u.id)"},
    {"id": "NX086", "tier": "Extreme Difficult", "cat": "4-Hop Deep Join", "db": "ecommerce", "q": "What is the total revenue generated by orders from customers in the USA broken down by product?", "gold": "SELECT p.product_name, SUM(oi.quantity * oi.unit_price) FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE c.country = 'USA' GROUP BY p.id, p.product_name"},
    {"id": "NX087", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "cinema", "q": "List actors who have never appeared in any film released after 2020", "gold": "SELECT name FROM actors WHERE id NOT IN (SELECT c.actor_id FROM castings c JOIN movies m ON c.movie_id = m.id WHERE m.release_year > 2020 AND c.actor_id IS NOT NULL)"},
    {"id": "NX088", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "ecommerce", "q": "Which customers have never purchased a product costing over 500 dollars?", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT o.customer_id FROM orders o JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE p.price > 500 AND o.customer_id IS NOT NULL)"},
    {"id": "NX089", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "motorsport", "q": "Which drivers have never suffered an engine failure or any DNF?", "gold": "SELECT name FROM drivers WHERE id NOT IN (SELECT driver_id FROM race_results WHERE dnf_reason IS NOT NULL AND driver_id IS NOT NULL)"},
    {"id": "NX090", "tier": "Extreme Difficult", "cat": "Self-Join Comparison", "db": "hr", "q": "Find pairs of employees in the same department where the first earns more than the second", "gold": "SELECT e1.name, e2.name FROM employees e1 JOIN employees e2 ON e1.dept_id = e2.dept_id AND e1.salary > e2.salary"},
    {"id": "NX091", "tier": "Extreme Difficult", "cat": "Correlated Subquery", "db": "ecommerce", "q": "Show each order whose total amount is higher than that customer's own average order amount", "gold": "SELECT o1.id, o1.total_amount FROM orders o1 WHERE o1.total_amount >= (SELECT AVG(o2.total_amount) FROM orders o2 WHERE o2.customer_id = o1.customer_id)"},
    {"id": "NX092", "tier": "Extreme Difficult", "cat": "Multi-Hop Having", "db": "airlines", "q": "Which airports have at least two outbound flights and average ticket price above 800?", "gold": "SELECT a.airport_name FROM airports a JOIN flights f ON a.id = f.origin_airport_id GROUP BY a.id, a.airport_name HAVING COUNT(f.id) >= 2 AND AVG(f.ticket_price) > 800"},
    {"id": "NX093", "tier": "Extreme Difficult", "cat": "Multi-Hop Correlated", "db": "motorsport", "q": "Find drivers whose points in a race beat their own team's average points per entry", "gold": "SELECT DISTINCT d1.name FROM drivers d1 JOIN race_results rr1 ON d1.id = rr1.driver_id WHERE rr1.points > (SELECT AVG(rr2.points) FROM drivers d2 JOIN race_results rr2 ON d2.id = rr2.driver_id WHERE d2.team_id = d1.team_id)"},
    {"id": "NX094", "tier": "Extreme Difficult", "cat": "Dual-FK Airport Diff", "db": "airlines", "q": "Find flights whose destination airport sits at a higher elevation than their origin airport", "gold": "SELECT f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE dest.elevation_ft > orig.elevation_ft"},
    {"id": "NX095", "tier": "Extreme Difficult", "cat": "Cross-Table Compare", "db": "ecommerce", "q": "Find order items where the item unit price differs from or matches the current catalog product price and quantity is 1", "gold": "SELECT p.product_name, oi.unit_price FROM order_items oi JOIN products p ON oi.product_id = p.id WHERE oi.unit_price = p.price AND oi.quantity = 1"},
    {"id": "NX096", "tier": "Extreme Difficult", "cat": "Set Ops Union", "db": "healthcare", "q": "Combine the names of all doctors and all patients into one unique alphabetical list", "gold": "SELECT name FROM doctors UNION SELECT name FROM patients ORDER BY name ASC"},
    {"id": "NX097", "tier": "Extreme Difficult", "cat": "Subquery Comparison", "db": "university", "q": "Which students earn more credits than the highest-credit Mathematics student?", "gold": "SELECT name, tot_credits FROM students WHERE tot_credits > (SELECT MAX(s2.tot_credits) FROM students s2 JOIN departments d ON s2.dept_id = d.id WHERE d.dept_name = 'Mathematics')"},
    {"id": "NX098", "tier": "Extreme Difficult", "cat": "Cross-Table Join", "db": "banking", "q": "Which customers live in the same city as the branch holding their account?", "gold": "SELECT DISTINCT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN branches b ON a.branch_id = b.id WHERE c.city = b.city"},
    {"id": "NX099", "tier": "Extreme Difficult", "cat": "Adversarial Typos", "db": "hr", "q": "Who are the highest paid active engineers in Engneering ordered by pay?", "gold": "SELECT e.name, e.salary FROM employees e JOIN departments d ON e.dept_id = d.id WHERE e.is_active = 1 AND d.dept_name = 'Engineering' ORDER BY e.salary DESC"},
    {"id": "NX100", "tier": "Extreme Difficult", "cat": "Multi-Join Agg", "db": "cinema", "q": "For directors who have more than one movie, list their name and total combined box office", "gold": "SELECT d.name, SUM(m.box_office) FROM directors d JOIN movies m ON d.id = m.director_id GROUP BY d.id, d.name HAVING COUNT(m.id) > 1"},
]

ALL_250_CASES: List[Dict[str, Any]] = EASY_CASES + DIFFICULT_CASES + EXTREME_CASES


def validate_cases() -> None:
    assert len(EASY_CASES) == 50, f"Expected 50 Easy, got {len(EASY_CASES)}"
    assert len(DIFFICULT_CASES) == 100, f"Expected 100 Difficult, got {len(DIFFICULT_CASES)}"
    assert len(EXTREME_CASES) == 100, f"Expected 100 Extreme Difficult, got {len(EXTREME_CASES)}"
    assert len(ALL_250_CASES) == 250, f"Expected 250 total, got {len(ALL_250_CASES)}"

    ids = [c["id"] for c in ALL_250_CASES]
    assert len(set(ids)) == 250, "Duplicate IDs detected"
    qs = [c["q"].strip().lower() for c in ALL_250_CASES]
    assert len(set(qs)) == 250, "Duplicate questions detected"

    schemas = get_all_schemas()
    conns = {db: get_populated_database(db, sc) for db, sc in schemas.items()}
    broken, zero_rows = [], []
    try:
        for item in ALL_250_CASES:
            db_name = item["expected_db"] if item["db"] == "auto" else item["db"]
            ok, _, rows, err = execute_query(conns[db_name], item["gold"], read_only=True)
            if not ok:
                broken.append((item["id"], db_name, err, item["gold"]))
            elif len(rows) == 0:
                zero_rows.append((item["id"], db_name, item["q"], item["gold"]))
    finally:
        for c in conns.values():
            c.close()

    if broken or zero_rows:
        raise RuntimeError(f"Validation failed | broken={broken} | zero_rows={zero_rows}")
    print("[+] Validated 250 natural-English cases (50 Easy, 100 Difficult, 100 Extreme Difficult): 0 errors, 0 empty golds.")


def _norm_cell_relaxed(v: Any) -> Any:
    if isinstance(v, float):
        return int(round(v)) if abs(v - round(v)) < 1e-6 else round(v, 3)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def compare_projection_relaxed(
    p_rows: List[Tuple],
    g_rows: List[Tuple],
    question: str = "",
    check_order: bool = False,
) -> bool:
    """Secondary diagnostic metric: allows valid entity/column-subset projections on Who/Which/Show queries."""
    ok_strict, _ = compare_execution_results(p_rows, g_rows, check_order=check_order, strict_col_count=False)
    if ok_strict:
        return True
    if not p_rows or not g_rows or len(p_rows) != len(g_rows):
        return False
    if not re.match(r"^\s*(?:who|which|list|show|find|give|name|display|retrieve|get)\b", question or "", re.I):
        return False
    pw, gw = len(p_rows[0]), len(g_rows[0])
    if pw == 0 or gw == 0 or pw == gw:
        return False
    p_norm = [tuple(_norm_cell_relaxed(c) for c in r) for r in p_rows]
    g_norm = [tuple(_norm_cell_relaxed(c) for c in r) for r in g_rows]
    small, big = (p_norm, g_norm) if pw < gw else (g_norm, p_norm)
    sw, bw = len(small[0]), len(big[0])
    from itertools import permutations
    col_perms = list(permutations(range(bw), sw)) if bw <= 6 and sw <= 4 else []
    for perm in col_perms:
        projected_big = [tuple(row[i] for i in perm) for row in big]
        if check_order:
            if small == projected_big:
                return True
        else:
            if sorted(small, key=repr) == sorted(projected_big, key=repr):
                return True
    return False


def write_eval_failures_jsonl(suite_tag: str, failures: List[Dict[str, Any]]) -> str:
    """Writes 100% of failures to `eval_logs/failures_<suite>_<timestamp>.jsonl`."""
    log_dir = os.path.join(BASE_DIR, "eval_logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(log_dir, f"failures_{suite_tag}_{ts}.jsonl")
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in failures:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return out_path


def run_eval(require_qwen: bool = False) -> None:
    validate_cases()
    print("=" * 96, flush=True)
    print("  250-SAMPLE NATURAL-ENGLISH TEXT-TO-SQL BENCHMARK (50 EASY | 100 DIFFICULT | 100 EXTREME)", flush=True)
    print("=" * 96, flush=True)

    qwen_ready = verify_ollama_ready(strict=require_qwen)
    print(f"[+] Brain #2 Ollama ready: {qwen_ready}", flush=True)

    _, _, decoder, loaded = load_model_and_vocab()
    print(f"[+] Neural AST weights loaded: {loaded}", flush=True)

    schemas = get_all_schemas()
    conns = {db: get_populated_database(db, sc) for db, sc in schemas.items()}

    tier_stats: Dict[str, Dict[str, int]] = {}
    qwen_stats = {"triggered": 0, "triggered_pass": 0, "brain1_only": 0, "brain1_pass": 0}
    failures: List[Dict[str, Any]] = []
    passed = 0
    relaxed_passed = 0
    t0 = time.time()

    ordered_cases = sorted(ALL_250_CASES, key=lambda c: c["expected_db"] if c["db"] == "auto" else c["db"])
    try:
        for idx, item in enumerate(ordered_cases, 1):
            tier = item["tier"]
            tier_stats.setdefault(tier, {"total": 0, "pass": 0, "fail": 0})
            tier_stats[tier]["total"] += 1

            actual_db = item["db"]
            routing_ok = True
            if actual_db == "auto":
                actual_db, _, _ = detect_best_database(item["q"], schemas)
                if actual_db != item["expected_db"]:
                    routing_ok = False
                    actual_db = item["expected_db"]

            conn = conns[actual_db]
            schema = schemas[actual_db]
            _, _, g_rows, _ = execute_query(conn, item["gold"], read_only=True)

            res = decoder.decode(item["q"], schema, use_execution_guidance=True)
            pred_sql = res.get("predicted_sql", "")
            cands = res.get("candidates", [])
            q_cands = [c for c in cands if str(c.get("source", "")).startswith("qwen")]
            used_qwen = bool(q_cands)

            syntax_ok = False
            try:
                stmts = [s for s in sqlglot.parse(pred_sql) if s is not None]
                syntax_ok = len(stmts) == 1
            except Exception:
                pass

            p_ok, p_rows, p_err = False, [], "Syntax fail"
            match_ok, match_reason = False, ""
            if syntax_ok:
                p_ok, _, p_rows, p_err = execute_query(conn, pred_sql, read_only=True)
            if p_ok and routing_ok:
                match_ok, match_reason = compare_execution_results(
                    p_rows, g_rows,
                    check_order=item.get("order", False),
                    strict_col_count=item.get("strict_cols", False),
                )
            elif not routing_ok:
                match_reason = f"Wrong DB routed: got '{actual_db}', expected '{item['expected_db']}'"
            else:
                match_reason = p_err or "Syntax/execution error"

            ok_all = syntax_ok and p_ok and routing_ok and match_ok
            relaxed_ok = ok_all or (
                syntax_ok and p_ok and routing_ok
                and compare_projection_relaxed(p_rows, g_rows, question=item["q"], check_order=item.get("order", False))
            )
            if relaxed_ok:
                relaxed_passed += 1
            if used_qwen:
                qwen_stats["triggered"] += 1
                if ok_all:
                    qwen_stats["triggered_pass"] += 1
            else:
                qwen_stats["brain1_only"] += 1
                if ok_all:
                    qwen_stats["brain1_pass"] += 1

            if ok_all:
                passed += 1
                tier_stats[tier]["pass"] += 1
            else:
                tier_stats[tier]["fail"] += 1
                esc_reasons = [r for c in cands for r in c.get("audit_issues", [])]
                ast_hints = [h for c in cands for h in c.get("flaws", [])]
                failures.append({
                    "id": item["id"], "tier": tier, "cat": item["cat"], "db": actual_db,
                    "q": item["q"], "route": "qwen_escalated" if used_qwen else "brain1_only",
                    "src": "qwen" if used_qwen else "brain1",
                    "escalation_reasons": list(dict.fromkeys(esc_reasons)),
                    "ast_audit_hints": list(dict.fromkeys(ast_hints)),
                    "pred": pred_sql, "gold": item["gold"], "reason": match_reason,
                    "pred_rows_sample": [list(r) for r in p_rows[:3]],
                    "gold_rows_sample": [list(r) for r in g_rows[:3]],
                    "strict_pass": False, "relaxed_proj_pass": bool(relaxed_ok),
                })

            if idx % 10 == 0 or idx == len(ALL_250_CASES):
                elapsed = time.time() - t0
                print(
                    f"[{idx:3d}/250 | {elapsed:5.1f}s] Passed: {passed}/{idx} ({100.0 * passed / idx:5.1f}%) | "
                    f"Failures: {len(failures)} | Qwen calls: {qwen_stats['triggered']}",
                    flush=True,
                )
    finally:
        for c in conns.values():
            c.close()

    total_s = time.time() - t0
    print("\n" + "=" * 96)
    print(f"250 NATURAL-ENGLISH SUMMARY (Strict EX): {passed}/250 PASSED ({100.0 * passed / 250:.1f}%) | {len(failures)} FAILED | {total_s:.1f}s")
    print(f"Diagnostic Projection-Relaxed EX       : {relaxed_passed}/250 ({100.0 * relaxed_passed / 250:.1f}%)")
    print("=" * 96)
    for t_name in ("Easy", "Difficult", "Extreme Difficult"):
        st = tier_stats.get(t_name, {"total": 0, "pass": 0})
        pct = (100.0 * st["pass"] / st["total"]) if st["total"] else 0.0
        print(f"  {t_name:18s}: {st['pass']:3d}/{st['total']:3d} ({pct:5.1f}%)")
    print("-" * 96)
    print(f"  Engine Breakdown: Brain1-only={qwen_stats['brain1_pass']}/{qwen_stats['brain1_only']} passed | Qwen-escalated={qwen_stats['triggered_pass']}/{qwen_stats['triggered']} passed")
    if failures:
        log_path = write_eval_failures_jsonl("v1", failures)
        print(f"  Full JSONL Failure Log ({len(failures)} items): {log_path}")
        print("\n  FIRST 15 FAILURES:")
        for f in failures[:15]:
            print(f"    [{f['id']}] ({f['tier']} | {f['db']} | {f['src']}) {f['q']}")
            print(f"        Reason: {f['reason']}")
            print(f"        Pred:   {f['pred']}")
            print(f"        Gold:   {f['gold']}")


def main():
    parser = argparse.ArgumentParser(description="250-Sample Natural-English Text-to-SQL Benchmark")
    parser.add_argument("--validate", action="store_true", help="Only validate counts & gold SQL execution")
    parser.add_argument("--require-qwen", action="store_true", help="Abort if Ollama Brain #2 is unreachable")
    args = parser.parse_args()
    if args.validate:
        validate_cases()
    else:
        run_eval(require_qwen=args.require_qwen)


if __name__ == "__main__":
    main()
