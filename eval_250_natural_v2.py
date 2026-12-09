"""
eval_250_natural_v2.py: Second 250-Sample Natural-English Text-to-SQL Benchmark
(50 Easy | 100 Difficult | 100 Extreme Difficult) — completely disjoint from eval_250_natural.py.

Usage:
    python eval_250_natural_v2.py --validate   # Check counts, uniqueness vs v1, and all 250 gold queries
    python -u eval_250_natural_v2.py           # Run full 250-sample exact-execution benchmark
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List

import sqlglot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from database import execute_query, get_all_schemas, get_populated_database
from eval_250_natural import compare_projection_relaxed, write_eval_failures_jsonl
from inference import detect_best_database
from qwen_helper import get_ollama_call_stats, reset_ollama_call_stats, verify_ollama_ready
from test_suite import compare_execution_results, load_model_and_vocab


# ==============================================================================
# 50 EASY NATURAL-ENGLISH SAMPLES (NV2_E001 - NV2_E050)
# ==============================================================================
EASY_CASES: List[Dict[str, Any]] = [
    # HR (6)
    {"id": "NV2_E001", "tier": "Easy", "cat": "Basic Filter", "db": "hr", "q": "Show every HR employee who is at least 40 years old", "gold": "SELECT name FROM employees WHERE age >= 40"},
    {"id": "NV2_E002", "tier": "Easy", "cat": "Order & Limit", "db": "hr", "order": True, "q": "Name the top five best-paid employees and their salaries", "gold": "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 5"},
    {"id": "NV2_E003", "tier": "Easy", "cat": "Scalar Agg", "db": "hr", "q": "What is the combined budget of every department?", "gold": "SELECT SUM(budget) FROM departments"},
    {"id": "NV2_E004", "tier": "Easy", "cat": "Basic Filter", "db": "hr", "q": "Which job positions pay a maximum salary of 100000 or more?", "gold": "SELECT title FROM jobs WHERE max_salary >= 100000"},
    {"id": "NV2_E005", "tier": "Easy", "cat": "Date Filter", "db": "hr", "q": "Who was hired during or after 2022?", "gold": "SELECT name FROM employees WHERE hire_date >= '2022-01-01'"},
    {"id": "NV2_E006", "tier": "Easy", "cat": "LIKE Filter", "db": "hr", "q": "Find employees whose name includes the letter z or ends with n", "gold": "SELECT name FROM employees WHERE name LIKE '%z%' OR name LIKE '%n'"},

    # ECOMMERCE (6)
    {"id": "NV2_E007", "tier": "Easy", "cat": "Basic Filter", "db": "ecommerce", "q": "Which products cost under 100 dollars?", "gold": "SELECT product_name FROM products WHERE price < 100"},
    {"id": "NV2_E008", "tier": "Easy", "cat": "Basic Filter", "db": "ecommerce", "q": "List customers from Germany or the UK", "gold": "SELECT name FROM customers WHERE country IN ('Germany', 'UK')"},
    {"id": "NV2_E009", "tier": "Easy", "cat": "Order & Limit", "db": "ecommerce", "order": True, "q": "Show the two priciest products with their prices", "gold": "SELECT product_name, price FROM products ORDER BY price DESC LIMIT 2"},
    {"id": "NV2_E010", "tier": "Easy", "cat": "Scalar Agg", "db": "ecommerce", "q": "What is the average customer rating across all product reviews?", "gold": "SELECT AVG(rating) FROM reviews"},
    {"id": "NV2_E011", "tier": "Easy", "cat": "Date Filter", "db": "ecommerce", "q": "Which orders were placed on or after October 12, 2023?", "gold": "SELECT id FROM orders WHERE order_date >= '2023-10-12'"},
    {"id": "NV2_E012", "tier": "Easy", "cat": "LIKE Filter", "db": "ecommerce", "q": "Find products that have Monitor or Keyboard in their name", "gold": "SELECT product_name FROM products WHERE product_name LIKE '%Monitor%' OR product_name LIKE '%Keyboard%'"},

    # UNIVERSITY (6)
    {"id": "NV2_E013", "tier": "Easy", "cat": "Basic Filter", "db": "university", "q": "Show all 4-credit courses", "gold": "SELECT title FROM courses WHERE credits = 4"},
    {"id": "NV2_E014", "tier": "Easy", "cat": "Basic Filter", "db": "university", "q": "Which instructors earn strictly less than 100000?", "gold": "SELECT name FROM instructors WHERE salary < 100000"},
    {"id": "NV2_E015", "tier": "Easy", "cat": "Scalar Agg", "db": "university", "q": "How many students are in the university?", "gold": "SELECT COUNT(*) FROM students"},
    {"id": "NV2_E016", "tier": "Easy", "cat": "Order & Limit", "db": "university", "order": True, "q": "List students from highest total credits to lowest along with their credits", "gold": "SELECT name, tot_credits FROM students ORDER BY tot_credits DESC"},
    {"id": "NV2_E017", "tier": "Easy", "cat": "LIKE Filter", "db": "university", "q": "Find instructors whose name mentions Alan or Ada", "gold": "SELECT name FROM instructors WHERE name LIKE '%Alan%' OR name LIKE '%Ada%'"},
    {"id": "NV2_E018", "tier": "Easy", "cat": "Simple Group", "db": "university", "strict_cols": True, "q": "Count how many courses exist for each credit value", "gold": "SELECT credits, COUNT(*) FROM courses GROUP BY credits"},

    # BANKING (6)
    {"id": "NV2_E019", "tier": "Easy", "cat": "Basic Filter", "db": "banking", "q": "Which bank customers live in Gotham or Metropolis?", "gold": "SELECT name FROM customers WHERE city IN ('Gotham', 'Metropolis')"},
    {"id": "NV2_E020", "tier": "Easy", "cat": "Range Filter", "db": "banking", "q": "Find customers with credit scores between 750 and 820", "gold": "SELECT name FROM customers WHERE credit_score BETWEEN 750 AND 820"},
    {"id": "NV2_E021", "tier": "Easy", "cat": "Scalar Agg", "db": "banking", "q": "What is the largest loan amount ever issued?", "gold": "SELECT MAX(loan_amount) FROM loans"},
    {"id": "NV2_E022", "tier": "Easy", "cat": "Basic Filter", "db": "banking", "q": "Show transactions strictly bigger than 1000 dollars", "gold": "SELECT id, amount FROM transactions WHERE amount > 1000"},
    {"id": "NV2_E023", "tier": "Easy", "cat": "Distinct", "db": "banking", "q": "List every distinct transaction type", "gold": "SELECT DISTINCT txn_type FROM transactions"},
    {"id": "NV2_E024", "tier": "Easy", "cat": "Simple Group", "db": "banking", "strict_cols": True, "q": "Find the total transaction volume for each transaction type", "gold": "SELECT txn_type, SUM(amount) FROM transactions GROUP BY txn_type"},

    # HEALTHCARE (5)
    {"id": "NV2_E025", "tier": "Easy", "cat": "Basic Filter", "db": "healthcare", "q": "Which patients are 35 years old or younger?", "gold": "SELECT name FROM patients WHERE age <= 35"},
    {"id": "NV2_E026", "tier": "Easy", "cat": "Basic Filter", "db": "healthcare", "q": "Show prescriptions written for Aspirin or Lisinopril", "gold": "SELECT medication, dosage FROM prescriptions WHERE medication IN ('Aspirin', 'Lisinopril')"},
    {"id": "NV2_E027", "tier": "Easy", "cat": "Order & Limit", "db": "healthcare", "order": True, "q": "List all patients from oldest to youngest along with their ages", "gold": "SELECT name, age FROM patients ORDER BY age DESC"},
    {"id": "NV2_E028", "tier": "Easy", "cat": "Scalar Agg", "db": "healthcare", "q": "How many scheduled appointments exist?", "gold": "SELECT COUNT(*) FROM appointments WHERE status = 'Scheduled'"},
    {"id": "NV2_E029", "tier": "Easy", "cat": "Basic Filter", "db": "healthcare", "q": "Which hospital departments sit above the second floor?", "gold": "SELECT dept_name FROM departments WHERE floor > 2"},

    # AIRLINES (5)
    {"id": "NV2_E030", "tier": "Easy", "cat": "Boolean Flag", "db": "airlines", "q": "List flight numbers for active flights that were not cancelled", "gold": "SELECT flight_no FROM flights WHERE is_cancelled = 0"},
    {"id": "NV2_E031", "tier": "Easy", "cat": "Basic Filter", "db": "airlines", "q": "Which airports are located at an elevation higher than 300 feet?", "gold": "SELECT airport_name FROM airports WHERE elevation_ft > 300"},
    {"id": "NV2_E032", "tier": "Easy", "cat": "Basic Filter", "db": "airlines", "q": "Show bookings in First or Business class", "gold": "SELECT id, seat_class, total_paid FROM bookings WHERE seat_class IN ('First', 'Business')"},
    {"id": "NV2_E033", "tier": "Easy", "cat": "Scalar Agg", "db": "airlines", "q": "What is the average baggage weight across bookings?", "gold": "SELECT AVG(baggage_kg) FROM bookings"},
    {"id": "NV2_E034", "tier": "Easy", "cat": "Distinct", "db": "airlines", "q": "Show every distinct passenger nationality", "gold": "SELECT DISTINCT nationality FROM passengers"},

    # CINEMA (5)
    {"id": "NV2_E035", "tier": "Easy", "cat": "Boolean Flag", "db": "cinema", "q": "Which movies have won at least one Oscar?", "gold": "SELECT title FROM movies WHERE oscar_won = 1"},
    {"id": "NV2_E036", "tier": "Easy", "cat": "Basic Filter", "db": "cinema", "q": "List films longer than two and a half hours (150 minutes)", "gold": "SELECT title FROM movies WHERE duration_mins > 150"},
    {"id": "NV2_E037", "tier": "Easy", "cat": "Order & Limit", "db": "cinema", "order": True, "q": "Show the top two highest-rated movies and their ratings", "gold": "SELECT title, rating FROM movies ORDER BY rating DESC LIMIT 2"},
    {"id": "NV2_E038", "tier": "Easy", "cat": "Basic Filter", "db": "cinema", "q": "Which screenings took place in New York?", "gold": "SELECT id, show_date, tickets_sold FROM screenings WHERE theater_city = 'New York'"},
    {"id": "NV2_E039", "tier": "Easy", "cat": "Simple Group", "db": "cinema", "strict_cols": True, "q": "How many movies belong to each genre?", "gold": "SELECT genre, COUNT(*) FROM movies GROUP BY genre"},

    # MOTORSPORT (5)
    {"id": "NV2_E040", "tier": "Easy", "cat": "Basic Filter", "db": "motorsport", "q": "Which teams have won more than 8 championships?", "gold": "SELECT team_name FROM teams WHERE championships > 8"},
    {"id": "NV2_E041", "tier": "Easy", "cat": "Basic Filter", "db": "motorsport", "q": "List Grand Prix races with more than 55 laps", "gold": "SELECT race_name FROM races WHERE laps > 55"},
    {"id": "NV2_E042", "tier": "Easy", "cat": "Order & Limit", "db": "motorsport", "order": True, "q": "Show the three highest-paid Formula 1 drivers and their salaries", "gold": "SELECT name, salary FROM drivers ORDER BY salary DESC LIMIT 3"},
    {"id": "NV2_E043", "tier": "Easy", "cat": "Null Filter", "db": "motorsport", "q": "How many race results finished cleanly without any DNF reason?", "gold": "SELECT COUNT(*) FROM race_results WHERE dnf_reason IS NULL"},
    {"id": "NV2_E044", "tier": "Easy", "cat": "Scalar Agg", "db": "motorsport", "q": "What was the quickest fastest-lap time recorded across all race results?", "gold": "SELECT MIN(fastest_lap_sec) FROM race_results"},

    # ENTERPRISE_SAAS (6)
    {"id": "NV2_E045", "tier": "Easy", "cat": "Basic Filter", "db": "enterprise_saas", "q": "Which organizations are in the Technology or Finance industries?", "gold": "SELECT org_name FROM organizations WHERE industry IN ('Technology', 'Finance')"},
    {"id": "NV2_E046", "tier": "Easy", "cat": "Basic Filter", "db": "enterprise_saas", "q": "Find support tickets marked High or Critical priority", "gold": "SELECT id, priority FROM support_tickets WHERE priority IN ('High', 'Critical')"},
    {"id": "NV2_E047", "tier": "Easy", "cat": "Order & Limit", "db": "enterprise_saas", "order": True, "q": "Rank organizations by employee count from largest to smallest", "gold": "SELECT org_name, employee_count FROM organizations ORDER BY employee_count DESC"},
    {"id": "NV2_E048", "tier": "Easy", "cat": "Null Filter", "db": "enterprise_saas", "q": "Which users report directly to a manager?", "gold": "SELECT name FROM users WHERE manager_id IS NOT NULL"},
    {"id": "NV2_E049", "tier": "Easy", "cat": "Scalar Agg", "db": "enterprise_saas", "q": "What is the average resolution time in hours for resolved tickets?", "gold": "SELECT AVG(resolution_hours) FROM support_tickets WHERE is_resolved = 1"},
    {"id": "NV2_E050", "tier": "Easy", "cat": "Simple Group", "db": "enterprise_saas", "strict_cols": True, "q": "Count how many users work in each organization ID", "gold": "SELECT org_id, COUNT(*) FROM users GROUP BY org_id"},
]


# ==============================================================================
# 100 DIFFICULT NATURAL-ENGLISH SAMPLES (NV2_D001 - NV2_D100)
# ==============================================================================
DIFFICULT_CASES: List[Dict[str, Any]] = [
    # HR (11)
    {"id": "NV2_D001", "tier": "Difficult", "cat": "Join + Filter", "db": "hr", "q": "Show employees working in Sales or Marketing", "gold": "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name IN ('Sales', 'Marketing')"},
    {"id": "NV2_D002", "tier": "Difficult", "cat": "Join + Group", "db": "hr", "strict_cols": True, "q": "What is the highest salary paid inside each department?", "gold": "SELECT d.dept_name, MAX(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name"},
    {"id": "NV2_D003", "tier": "Difficult", "cat": "Group + Having", "db": "hr", "q": "Which departments spend more than 250000 in combined salaries?", "gold": "SELECT d.dept_name FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.dept_name HAVING SUM(e.salary) > 250000"},
    {"id": "NV2_D004", "tier": "Difficult", "cat": "Entity Comparison", "db": "hr", "q": "Find employees who joined earlier than Hannah Abbott", "gold": "SELECT name FROM employees WHERE hire_date < (SELECT hire_date FROM employees WHERE name = 'Hannah Abbott')"},
    {"id": "NV2_D005", "tier": "Difficult", "cat": "Correlated Subquery", "db": "hr", "q": "Which employees earn less than the average salary of their own department?", "gold": "SELECT e1.name FROM employees e1 WHERE e1.salary < (SELECT AVG(e2.salary) FROM employees e2 WHERE e2.dept_id = e1.dept_id)"},
    {"id": "NV2_D006", "tier": "Difficult", "cat": "Set Intersect", "db": "hr", "q": "Which employee names appear both in Engineering and in the salary history table?", "gold": "SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Engineering' INTERSECT SELECT e.name FROM employees e JOIN salaries s ON e.id = s.emp_id"},
    {"id": "NV2_D007", "tier": "Difficult", "cat": "Set Except", "db": "hr", "q": "List employees who make over 80000 except those working in Finance", "gold": "SELECT e.name FROM employees e WHERE e.salary > 80000 EXCEPT SELECT e.name FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Finance'"},
    {"id": "NV2_D008", "tier": "Difficult", "cat": "Self-Join Pairs", "db": "hr", "q": "Find pairs of employees in the same department where the first is older than the second", "gold": "SELECT e1.name, e2.name FROM employees e1 JOIN employees e2 ON e1.dept_id = e2.dept_id AND e1.age > e2.age"},
    {"id": "NV2_D009", "tier": "Difficult", "cat": "CASE Categorization", "db": "hr", "q": "Tag departments with a budget at or above 1 million as Large Budget and others as Standard Budget", "gold": "SELECT dept_name, CASE WHEN budget >= 1000000 THEN 'Large Budget' ELSE 'Standard Budget' END FROM departments"},
    {"id": "NV2_D010", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "hr", "strict_cols": True, "q": "List every employee and how many salary entries they have including zero for none", "gold": "SELECT e.name, COUNT(s.id) FROM employees e LEFT JOIN salaries s ON e.id = s.emp_id GROUP BY e.id, e.name"},
    {"id": "NV2_D011", "tier": "Difficult", "cat": "Scalar Subquery", "db": "hr", "q": "Which departments have a larger budget than the average department budget?", "gold": "SELECT dept_name FROM departments WHERE budget > (SELECT AVG(budget) FROM departments)"},

    # ECOMMERCE (11)
    {"id": "NV2_D012", "tier": "Difficult", "cat": "Multi-Table Join", "db": "ecommerce", "q": "List product names purchased by Alice Smith", "gold": "SELECT DISTINCT p.product_name FROM products p JOIN order_items oi ON p.id = oi.product_id JOIN orders o ON oi.order_id = o.id JOIN customers c ON o.customer_id = c.id WHERE c.name = 'Alice Smith'"},
    {"id": "NV2_D013", "tier": "Difficult", "cat": "Anti-Join", "db": "ecommerce", "q": "Show customers who never left a review", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM reviews WHERE customer_id IS NOT NULL)"},
    {"id": "NV2_D014", "tier": "Difficult", "cat": "Multi-Table Join", "db": "ecommerce", "q": "Which products received a 5-star review?", "gold": "SELECT p.product_name FROM products p JOIN reviews r ON p.id = r.product_id WHERE r.rating = 5"},
    {"id": "NV2_D015", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "ecommerce", "strict_cols": True, "q": "Show all products alongside their average rating including zero for unreviewed products", "gold": "SELECT p.product_name, COALESCE(AVG(r.rating), 0) FROM products p LEFT JOIN reviews r ON p.id = r.product_id GROUP BY p.id, p.product_name"},
    {"id": "NV2_D016", "tier": "Difficult", "cat": "Group + Having", "db": "ecommerce", "q": "Which orders contain more than one line item?", "gold": "SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(id) > 1"},
    {"id": "NV2_D017", "tier": "Difficult", "cat": "Set Except", "db": "ecommerce", "q": "Find products that were ordered but never reviewed", "gold": "SELECT p.product_name FROM products p JOIN order_items oi ON p.id = oi.product_id EXCEPT SELECT p.product_name FROM products p JOIN reviews r ON p.id = r.product_id"},
    {"id": "NV2_D018", "tier": "Difficult", "cat": "Compound Precedence", "db": "ecommerce", "q": "Find Delivered or Shipped orders placed by USA customers", "gold": "SELECT o.id FROM orders o JOIN customers c ON o.customer_id = c.id WHERE c.country = 'USA' AND (o.status = 'Delivered' OR o.status = 'Shipped')"},
    {"id": "NV2_D019", "tier": "Difficult", "cat": "Join + Group", "db": "ecommerce", "strict_cols": True, "q": "Calculate total money spent per country across all orders", "gold": "SELECT c.country, SUM(o.total_amount) FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.country"},
    {"id": "NV2_D020", "tier": "Difficult", "cat": "Correlated Subquery", "db": "ecommerce", "q": "Find products whose rating in a review equals the maximum rating across all reviews", "gold": "SELECT DISTINCT p.product_name FROM products p JOIN reviews r ON p.id = r.product_id WHERE r.rating = (SELECT MAX(rating) FROM reviews)"},
    {"id": "NV2_D021", "tier": "Difficult", "cat": "Arithmetic", "db": "ecommerce", "q": "Compute each order item's line total by multiplying quantity and unit price", "gold": "SELECT id, quantity * unit_price FROM order_items"},
    {"id": "NV2_D022", "tier": "Difficult", "cat": "Scalar Subquery", "db": "ecommerce", "q": "Which orders had a higher total amount than the average order?", "gold": "SELECT id FROM orders WHERE total_amount > (SELECT AVG(total_amount) FROM orders)"},

    # UNIVERSITY (11)
    {"id": "NV2_D023", "tier": "Difficult", "cat": "Multi-Table Join", "db": "university", "q": "Show courses taught in the same department as Dr. Richard Feynman", "gold": "SELECT c.title FROM courses c JOIN instructors i ON c.dept_id = i.dept_id WHERE i.name = 'Dr. Richard Feynman'"},
    {"id": "NV2_D024", "tier": "Difficult", "cat": "Join + Group", "db": "university", "strict_cols": True, "q": "Find the minimum and maximum instructor salary for every department", "gold": "SELECT d.dept_name, MIN(i.salary), MAX(i.salary) FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name"},
    {"id": "NV2_D025", "tier": "Difficult", "cat": "Join + Filter", "db": "university", "q": "Which students belong to the Physics or Literature departments?", "gold": "SELECT s.name FROM students s JOIN departments d ON s.dept_id = d.id WHERE d.dept_name IN ('Physics', 'Literature')"},
    {"id": "NV2_D026", "tier": "Difficult", "cat": "Group + Having", "db": "university", "q": "Which courses have more than one enrolled student?", "gold": "SELECT c.title FROM courses c JOIN enrollments e ON c.id = e.course_id GROUP BY c.id, c.title HAVING COUNT(e.student_id) > 1"},
    {"id": "NV2_D027", "tier": "Difficult", "cat": "Entity Comparison", "db": "university", "q": "Which instructors make more money than Dr. Alan Turing?", "gold": "SELECT name FROM instructors WHERE salary > (SELECT salary FROM instructors WHERE name = 'Dr. Alan Turing')"},
    {"id": "NV2_D028", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "university", "strict_cols": True, "q": "List every department and its total student count including zero if none", "gold": "SELECT d.dept_name, COUNT(s.id) FROM departments d LEFT JOIN students s ON d.id = s.dept_id GROUP BY d.id, d.dept_name"},
    {"id": "NV2_D029", "tier": "Difficult", "cat": "Anti-Join", "db": "university", "q": "Which students never got a B or B+ grade?", "gold": "SELECT name FROM students WHERE id NOT IN (SELECT student_id FROM enrollments WHERE grade IN ('B', 'B+') AND student_id IS NOT NULL)"},
    {"id": "NV2_D030", "tier": "Difficult", "cat": "Join + Order", "db": "university", "order": True, "q": "List departments ranked from highest average instructor salary to lowest", "gold": "SELECT d.dept_name, AVG(i.salary) FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name ORDER BY AVG(i.salary) DESC"},
    {"id": "NV2_D031", "tier": "Difficult", "cat": "Join + Filter", "db": "university", "q": "Show course titles where at least one student earned an A", "gold": "SELECT DISTINCT c.title FROM courses c JOIN enrollments e ON c.id = e.course_id WHERE e.grade = 'A'"},
    {"id": "NV2_D032", "tier": "Difficult", "cat": "Set Intersect", "db": "university", "q": "Which departments appear in both courses and students?", "gold": "SELECT d.dept_name FROM departments d JOIN courses c ON d.id = c.dept_id INTERSECT SELECT d.dept_name FROM departments d JOIN students s ON d.id = s.dept_id"},
    {"id": "NV2_D033", "tier": "Difficult", "cat": "Scalar Subquery", "db": "university", "q": "Find instructors paid below the average faculty salary", "gold": "SELECT name FROM instructors WHERE salary < (SELECT AVG(salary) FROM instructors)"},

    # BANKING (11)
    {"id": "NV2_D034", "tier": "Difficult", "cat": "Anti-Join", "db": "banking", "q": "Which customers have not taken out any loan?", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM loans WHERE customer_id IS NOT NULL)"},
    {"id": "NV2_D035", "tier": "Difficult", "cat": "Join + Filter", "db": "banking", "q": "List customers who made a Deposit transaction", "gold": "SELECT DISTINCT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id JOIN transactions t ON a.id = t.account_id WHERE t.txn_type = 'Deposit'"},
    {"id": "NV2_D036", "tier": "Difficult", "cat": "Join + Group", "db": "banking", "strict_cols": True, "q": "Show each customer's name and the number of accounts they own", "gold": "SELECT c.name, COUNT(a.id) FROM customers c JOIN accounts a ON c.id = a.customer_id GROUP BY c.id, c.name"},
    {"id": "NV2_D037", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "banking", "strict_cols": True, "q": "Show every account and its total transaction count including accounts with zero transactions", "gold": "SELECT a.id, COUNT(t.id) FROM accounts a LEFT JOIN transactions t ON a.id = t.account_id GROUP BY a.id"},
    {"id": "NV2_D038", "tier": "Difficult", "cat": "Group + Having", "db": "banking", "q": "Which branches have issued loans totaling over 30000?", "gold": "SELECT b.branch_name FROM branches b JOIN loans l ON b.id = l.branch_id GROUP BY b.id, b.branch_name HAVING SUM(l.loan_amount) > 30000"},
    {"id": "NV2_D039", "tier": "Difficult", "cat": "Set Intersect", "db": "banking", "q": "Find customers who have both an account and a loan", "gold": "SELECT c.name FROM customers c JOIN accounts a ON c.id = a.customer_id INTERSECT SELECT c.name FROM customers c JOIN loans l ON c.id = l.customer_id"},
    {"id": "NV2_D040", "tier": "Difficult", "cat": "Entity Comparison", "db": "banking", "q": "Which customers have a higher credit score than Johnathan Doe?", "gold": "SELECT name FROM customers WHERE credit_score > (SELECT credit_score FROM customers WHERE name = 'Johnathan Doe')"},
    {"id": "NV2_D041", "tier": "Difficult", "cat": "Compound Precedence", "db": "banking", "q": "Show Checking or Savings accounts with balances above 20000", "gold": "SELECT id, account_type, balance FROM accounts WHERE (account_type = 'Checking' OR account_type = 'Savings') AND balance > 20000"},
    {"id": "NV2_D042", "tier": "Difficult", "cat": "Multi-Table Join", "db": "banking", "q": "Find transactions occurring at Midtown Manhattan Branch", "gold": "SELECT t.id, t.amount, t.txn_type FROM transactions t JOIN accounts a ON t.account_id = a.id JOIN branches b ON a.branch_id = b.id WHERE b.branch_name = 'Midtown Manhattan Branch'"},
    {"id": "NV2_D043", "tier": "Difficult", "cat": "CASE Categorization", "db": "banking", "q": "Label customers with credit scores of 800 or more as Prime and others as Standard", "gold": "SELECT name, CASE WHEN credit_score >= 800 THEN 'Prime' ELSE 'Standard' END FROM customers"},
    {"id": "NV2_D044", "tier": "Difficult", "cat": "Join + Order", "db": "banking", "order": True, "q": "Show branches sorted from most accounts to fewest accounts", "gold": "SELECT b.branch_name, COUNT(a.id) FROM branches b JOIN accounts a ON b.id = a.branch_id GROUP BY b.id, b.branch_name ORDER BY COUNT(a.id) DESC"},

    # HEALTHCARE (11)
    {"id": "NV2_D045", "tier": "Difficult", "cat": "Join + Filter", "db": "healthcare", "q": "Which doctors belong to the Neurology department?", "gold": "SELECT doc.name FROM doctors doc JOIN departments d ON doc.dept_id = d.id WHERE d.dept_name = 'Neurology'"},
    {"id": "NV2_D046", "tier": "Difficult", "cat": "Anti-Join", "db": "healthcare", "q": "Find doctors who have not written any prescriptions", "gold": "SELECT name FROM doctors WHERE id NOT IN (SELECT doctor_id FROM prescriptions WHERE doctor_id IS NOT NULL)"},
    {"id": "NV2_D047", "tier": "Difficult", "cat": "Anti-Join", "db": "healthcare", "q": "Which patients never received a prescription?", "gold": "SELECT name FROM patients WHERE id NOT IN (SELECT patient_id FROM prescriptions WHERE patient_id IS NOT NULL)"},
    {"id": "NV2_D048", "tier": "Difficult", "cat": "Set Except", "db": "healthcare", "q": "Find patients who had an appointment but no prescription", "gold": "SELECT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id EXCEPT SELECT p.name FROM patients p JOIN prescriptions pr ON p.id = pr.patient_id"},
    {"id": "NV2_D049", "tier": "Difficult", "cat": "Set Except", "db": "healthcare", "q": "Find patients who received a prescription without having any appointment", "gold": "SELECT p.name FROM patients p JOIN prescriptions pr ON p.id = pr.patient_id EXCEPT SELECT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id"},
    {"id": "NV2_D050", "tier": "Difficult", "cat": "Multi-Table Join", "db": "healthcare", "q": "Show the medications prescribed to male patients", "gold": "SELECT pr.medication FROM prescriptions pr JOIN patients p ON pr.patient_id = p.id WHERE p.gender = 'Male'"},
    {"id": "NV2_D051", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "healthcare", "strict_cols": True, "q": "List every department and how many doctors work there including zero for empty departments", "gold": "SELECT d.dept_name, COUNT(doc.id) FROM departments d LEFT JOIN doctors doc ON d.id = doc.dept_id GROUP BY d.id, d.dept_name"},
    {"id": "NV2_D052", "tier": "Difficult", "cat": "Join + Group", "db": "healthcare", "strict_cols": True, "q": "Count prescriptions written by each doctor", "gold": "SELECT doc.name, COUNT(pr.id) FROM doctors doc JOIN prescriptions pr ON doc.id = pr.doctor_id GROUP BY doc.id, doc.name"},
    {"id": "NV2_D053", "tier": "Difficult", "cat": "Scalar Subquery", "db": "healthcare", "q": "Which patients are older than the average patient age?", "gold": "SELECT name FROM patients WHERE age > (SELECT AVG(age) FROM patients)"},
    {"id": "NV2_D054", "tier": "Difficult", "cat": "Multi-Table Join", "db": "healthcare", "q": "List patient names who have scheduled appointments with a doctor on floor 2 or 4", "gold": "SELECT DISTINCT p.name FROM patients p JOIN appointments a ON p.id = a.patient_id JOIN doctors doc ON a.doctor_id = doc.id JOIN departments d ON doc.dept_id = d.id WHERE a.status = 'Scheduled' AND d.floor IN (2, 4)"},
    {"id": "NV2_D055", "tier": "Difficult", "cat": "De Morgan", "db": "healthcare", "q": "Which patients are neither under 30 nor over 60 years old?", "gold": "SELECT name FROM patients WHERE age >= 30 AND age <= 60"},

    # AIRLINES (11)
    {"id": "NV2_D056", "tier": "Difficult", "cat": "Dual-FK Join", "db": "airlines", "q": "Which flights land in New York?", "gold": "SELECT f.flight_no FROM flights f JOIN airports a ON f.dest_airport_id = a.id WHERE a.city = 'New York'"},
    {"id": "NV2_D057", "tier": "Difficult", "cat": "Dual-FK Join", "db": "airlines", "q": "Show flight numbers departing from airports located in the USA", "gold": "SELECT f.flight_no FROM flights f JOIN airports a ON f.origin_airport_id = a.id WHERE a.country = 'USA'"},
    {"id": "NV2_D058", "tier": "Difficult", "cat": "Dual-FK Intersect", "db": "airlines", "q": "Which airports handle both departing and arriving flights?", "gold": "SELECT a.airport_name FROM airports a JOIN flights f ON a.id = f.origin_airport_id INTERSECT SELECT a.airport_name FROM airports a JOIN flights f ON a.id = f.dest_airport_id"},
    {"id": "NV2_D059", "tier": "Difficult", "cat": "Multi-Table Join", "db": "airlines", "q": "List passenger names who flew in Business class", "gold": "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id WHERE b.seat_class = 'Business'"},
    {"id": "NV2_D060", "tier": "Difficult", "cat": "Anti-Join", "db": "airlines", "q": "Which flights currently have zero bookings?", "gold": "SELECT flight_no FROM flights WHERE id NOT IN (SELECT flight_id FROM bookings WHERE flight_id IS NOT NULL)"},
    {"id": "NV2_D061", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "airlines", "strict_cols": True, "q": "List every airline and how many flights it schedules including zero", "gold": "SELECT a.airline_name, COUNT(f.id) FROM airlines a LEFT JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name"},
    {"id": "NV2_D062", "tier": "Difficult", "cat": "Group + Having", "db": "airlines", "q": "Which passengers made more than one flight booking?", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name HAVING COUNT(b.id) > 1"},
    {"id": "NV2_D063", "tier": "Difficult", "cat": "Correlated Subquery", "db": "airlines", "q": "Find flights whose distance exceeds the average distance of flights by the same airline", "gold": "SELECT f1.flight_no FROM flights f1 WHERE f1.distance_miles > (SELECT AVG(f2.distance_miles) FROM flights f2 WHERE f2.airline_id = f1.airline_id)"},
    {"id": "NV2_D064", "tier": "Difficult", "cat": "Multi-Table Join", "db": "airlines", "q": "Which passengers booked flights arriving at Heathrow Airport?", "gold": "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id JOIN airports a ON f.dest_airport_id = a.id WHERE a.airport_name = 'Heathrow Airport'"},
    {"id": "NV2_D065", "tier": "Difficult", "cat": "CASE Categorization", "db": "airlines", "q": "Mark flights over 3500 miles as Long Haul and shorter ones as Regional", "gold": "SELECT flight_no, CASE WHEN distance_miles > 3500 THEN 'Long Haul' ELSE 'Regional' END FROM flights"},
    {"id": "NV2_D066", "tier": "Difficult", "cat": "Join + Order", "db": "airlines", "order": True, "q": "Rank airlines from highest total booking revenue to lowest", "gold": "SELECT a.airline_name, SUM(b.total_paid) FROM airlines a JOIN flights f ON a.id = f.airline_id JOIN bookings b ON f.id = b.flight_id GROUP BY a.id, a.airline_name ORDER BY SUM(b.total_paid) DESC"},

    # CINEMA (11)
    {"id": "NV2_D067", "tier": "Difficult", "cat": "Join + Filter", "db": "cinema", "q": "Which directors made a Sci-Fi movie?", "gold": "SELECT DISTINCT d.name FROM directors d JOIN movies m ON d.id = m.director_id WHERE m.genre = 'Sci-Fi'"},
    {"id": "NV2_D068", "tier": "Difficult", "cat": "Multi-Table Join", "db": "cinema", "q": "Show movie titles that screened in New York", "gold": "SELECT DISTINCT m.title FROM movies m JOIN screenings s ON m.id = s.movie_id WHERE s.theater_city = 'New York'"},
    {"id": "NV2_D069", "tier": "Difficult", "cat": "Join + Group", "db": "cinema", "strict_cols": True, "q": "Find the total box office gross for each director", "gold": "SELECT d.name, SUM(m.box_office) FROM directors d JOIN movies m ON d.id = m.director_id GROUP BY d.id, d.name"},
    {"id": "NV2_D070", "tier": "Difficult", "cat": "Group + Having", "db": "cinema", "q": "Which actors appeared in more than one movie?", "gold": "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id GROUP BY a.id, a.name HAVING COUNT(DISTINCT c.movie_id) > 1"},
    {"id": "NV2_D071", "tier": "Difficult", "cat": "Scalar Subquery", "db": "cinema", "q": "Which movies earned more at the box office than the average film?", "gold": "SELECT title FROM movies WHERE box_office > (SELECT AVG(box_office) FROM movies)"},
    {"id": "NV2_D072", "tier": "Difficult", "cat": "Anti-Join", "db": "cinema", "q": "Find actors who have never appeared in a movie directed by Greta Gerwig", "gold": "SELECT name FROM actors WHERE id NOT IN (SELECT c.actor_id FROM castings c JOIN movies m ON c.movie_id = m.id JOIN directors d ON m.director_id = d.id WHERE d.name = 'Greta Gerwig' AND c.actor_id IS NOT NULL)"},
    {"id": "NV2_D073", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "cinema", "strict_cols": True, "q": "List every movie and its total screening ticket sales including zero if unscreened", "gold": "SELECT m.title, COALESCE(SUM(s.tickets_sold), 0) FROM movies m LEFT JOIN screenings s ON m.id = s.movie_id GROUP BY m.id, m.title"},
    {"id": "NV2_D074", "tier": "Difficult", "cat": "Entity Comparison", "db": "cinema", "q": "Which movies have a higher IMDb rating than Dune Part Two?", "gold": "SELECT title FROM movies WHERE rating > (SELECT rating FROM movies WHERE title = 'Dune Part Two')"},
    {"id": "NV2_D075", "tier": "Difficult", "cat": "Multi-Table Join", "db": "cinema", "q": "Show the character roles played by Cillian Murphy", "gold": "SELECT c.role_name FROM castings c JOIN actors a ON c.actor_id = a.id WHERE a.name = 'Cillian Murphy'"},
    {"id": "NV2_D076", "tier": "Difficult", "cat": "Set Intersect", "db": "cinema", "q": "Which movie titles appear in both castings and screenings?", "gold": "SELECT m.title FROM movies m JOIN castings c ON m.id = c.movie_id INTERSECT SELECT m.title FROM movies m JOIN screenings s ON m.id = s.movie_id"},
    {"id": "NV2_D077", "tier": "Difficult", "cat": "CASE Categorization", "db": "cinema", "q": "Classify movies making at least 800 million as Blockbuster and others as Hit", "gold": "SELECT title, CASE WHEN box_office >= 800 THEN 'Blockbuster' ELSE 'Hit' END FROM movies"},

    # MOTORSPORT (11)
    {"id": "NV2_D078", "tier": "Difficult", "cat": "Join + Filter", "db": "motorsport", "q": "Which drivers race for Scuderia Ferrari?", "gold": "SELECT d.name FROM drivers d JOIN teams t ON d.team_id = t.id WHERE t.team_name = 'Scuderia Ferrari'"},
    {"id": "NV2_D079", "tier": "Difficult", "cat": "Multi-Table Join", "db": "motorsport", "q": "Show race names held in Europe specifically Italy, UK, or Monaco", "gold": "SELECT r.race_name FROM races r JOIN circuits c ON r.circuit_id = c.id WHERE c.country IN ('Italy', 'UK', 'Monaco')"},
    {"id": "NV2_D080", "tier": "Difficult", "cat": "Join + Order", "db": "motorsport", "order": True, "q": "Rank Formula 1 teams by combined driver points descending", "gold": "SELECT t.team_name, SUM(rr.points) FROM teams t JOIN drivers d ON t.id = d.team_id JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.id, t.team_name ORDER BY SUM(rr.points) DESC"},
    {"id": "NV2_D081", "tier": "Difficult", "cat": "Correlated Subquery", "db": "motorsport", "q": "Find drivers earning more than the average salary on their own team", "gold": "SELECT d1.name FROM drivers d1 WHERE d1.salary > (SELECT AVG(d2.salary) FROM drivers d2 WHERE d2.team_id = d1.team_id)"},
    {"id": "NV2_D082", "tier": "Difficult", "cat": "Group + Having", "db": "motorsport", "q": "Which drivers won two or more races?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id WHERE rr.finish_position = 1 GROUP BY d.id, d.name HAVING COUNT(*) >= 2"},
    {"id": "NV2_D083", "tier": "Difficult", "cat": "Set Intersect", "db": "motorsport", "q": "Find drivers who scored points in both the Italian Grand Prix and the British Grand Prix", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id WHERE r.race_name = 'Italian Grand Prix' INTERSECT SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id WHERE r.race_name = 'British Grand Prix'"},
    {"id": "NV2_D084", "tier": "Difficult", "cat": "Entity Comparison", "db": "motorsport", "q": "Which drivers earn a higher salary than Charles Leclerc?", "gold": "SELECT name FROM drivers WHERE salary > (SELECT salary FROM drivers WHERE name = 'Charles Leclerc')"},
    {"id": "NV2_D085", "tier": "Difficult", "cat": "Anti-Join", "db": "motorsport", "q": "Which drivers never finished in first place in any race?", "gold": "SELECT name FROM drivers WHERE id NOT IN (SELECT driver_id FROM race_results WHERE finish_position = 1 AND driver_id IS NOT NULL)"},
    {"id": "NV2_D086", "tier": "Difficult", "cat": "Join + Group", "db": "motorsport", "strict_cols": True, "q": "How many races did each team's drivers participate in?", "gold": "SELECT t.team_name, COUNT(rr.id) FROM teams t JOIN drivers d ON t.id = d.team_id JOIN race_results rr ON d.id = rr.driver_id GROUP BY t.id, t.team_name"},
    {"id": "NV2_D087", "tier": "Difficult", "cat": "Compound Precedence", "db": "motorsport", "q": "Show UK or Italian teams that have won at least 8 championships", "gold": "SELECT team_name FROM teams WHERE (base_country = 'UK' OR base_country = 'Italy') AND championships >= 8"},
    {"id": "NV2_D088", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "motorsport", "strict_cols": True, "q": "Show every team and its total driver payroll including zero if no drivers", "gold": "SELECT t.team_name, COALESCE(SUM(d.salary), 0) FROM teams t LEFT JOIN drivers d ON t.id = d.team_id GROUP BY t.id, t.team_name"},

    # ENTERPRISE_SAAS (12)
    {"id": "NV2_D089", "tier": "Difficult", "cat": "Join + Filter", "db": "enterprise_saas", "q": "Which organizations subscribed to the Growth plan?", "gold": "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id JOIN plans p ON s.plan_id = p.id WHERE p.plan_name = 'Growth'"},
    {"id": "NV2_D090", "tier": "Difficult", "cat": "Self-Join Count", "db": "enterprise_saas", "strict_cols": True, "q": "Count how many direct reports each manager has", "gold": "SELECT m.name, COUNT(u.id) FROM users m JOIN users u ON m.id = u.manager_id GROUP BY m.id, m.name"},
    {"id": "NV2_D091", "tier": "Difficult", "cat": "Left Join Coalesce", "db": "enterprise_saas", "strict_cols": True, "q": "List every organization and how many support tickets it opened including zero for none", "gold": "SELECT o.org_name, COUNT(st.id) FROM organizations o LEFT JOIN support_tickets st ON o.id = st.org_id GROUP BY o.id, o.org_name"},
    {"id": "NV2_D092", "tier": "Difficult", "cat": "Multi-Table Join", "db": "enterprise_saas", "q": "Which users were assigned Critical or High priority tickets?", "gold": "SELECT DISTINCT u.name FROM users u JOIN support_tickets st ON u.id = st.assigned_user_id WHERE st.priority IN ('Critical', 'High')"},
    {"id": "NV2_D093", "tier": "Difficult", "cat": "Set Except", "db": "enterprise_saas", "q": "Which organizations have an active subscription except those that opened a Critical ticket?", "gold": "SELECT o.org_name FROM organizations o JOIN subscriptions s ON o.id = s.org_id WHERE s.status = 'Active' EXCEPT SELECT o.org_name FROM organizations o JOIN support_tickets st ON o.id = st.org_id WHERE st.priority = 'Critical'"},
    {"id": "NV2_D094", "tier": "Difficult", "cat": "Anti-Join", "db": "enterprise_saas", "q": "Which billing plans have no active subscriptions?", "gold": "SELECT plan_name FROM plans WHERE id NOT IN (SELECT plan_id FROM subscriptions WHERE status = 'Active' AND plan_id IS NOT NULL)"},
    {"id": "NV2_D095", "tier": "Difficult", "cat": "Arithmetic", "db": "enterprise_saas", "q": "Compute remaining unused seats for every active subscription", "gold": "SELECT o.org_name, p.max_seats - s.seats_used FROM subscriptions s JOIN organizations o ON s.org_id = o.id JOIN plans p ON s.plan_id = p.id WHERE s.status = 'Active'"},
    {"id": "NV2_D096", "tier": "Difficult", "cat": "Join + Group", "db": "enterprise_saas", "strict_cols": True, "q": "How many active users belong to each organization?", "gold": "SELECT o.org_name, COUNT(u.id) FROM organizations o JOIN users u ON o.id = u.org_id WHERE u.is_active = 1 GROUP BY o.id, o.org_name"},
    {"id": "NV2_D097", "tier": "Difficult", "cat": "Group + Having", "db": "enterprise_saas", "q": "Which organizations have more than one active user?", "gold": "SELECT o.org_name FROM organizations o JOIN users u ON o.id = u.org_id WHERE u.is_active = 1 GROUP BY o.id, o.org_name HAVING COUNT(u.id) > 1"},
    {"id": "NV2_D098", "tier": "Difficult", "cat": "Scalar Subquery", "db": "enterprise_saas", "q": "Which organizations have more employees than the average organization size?", "gold": "SELECT org_name FROM organizations WHERE employee_count > (SELECT AVG(employee_count) FROM organizations)"},
    {"id": "NV2_D099", "tier": "Difficult", "cat": "Multi-Table Join", "db": "enterprise_saas", "q": "Show ticket IDs along with the assigned user name and organization name", "gold": "SELECT st.id, u.name, o.org_name FROM support_tickets st JOIN users u ON st.assigned_user_id = u.id JOIN organizations o ON st.org_id = o.id"},
    {"id": "NV2_D100", "tier": "Difficult", "cat": "De Morgan", "db": "enterprise_saas", "q": "List subscriptions whose status is neither Cancelled nor Trial", "gold": "SELECT id, org_id, status FROM subscriptions WHERE status <> 'Cancelled' AND status <> 'Trial'"},
]


# ==============================================================================
# 100 EXTREME DIFFICULT NATURAL-ENGLISH SAMPLES (NV2_X001 - NV2_X100)
# ==============================================================================
EXTREME_CASES: List[Dict[str, Any]] = [
    # WINDOW FUNCTIONS (25)
    {"id": "NV2_X001", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "hr", "q": "Who is the youngest employee in each department?", "gold": "SELECT dept_id, name, age FROM (SELECT dept_id, name, age, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY age ASC) AS rn FROM employees) WHERE rn = 1"},
    {"id": "NV2_X002", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "hr", "q": "Find the earliest hired employee in every department", "gold": "SELECT dept_id, name, hire_date FROM (SELECT dept_id, name, hire_date, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY hire_date ASC) AS rn FROM employees) WHERE rn = 1"},
    {"id": "NV2_X003", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "hr", "order": True, "q": "Rank every employee across the whole company from highest salary to lowest using dense rank", "gold": "SELECT name, salary, DENSE_RANK() OVER (ORDER BY salary DESC) FROM employees ORDER BY salary DESC"},
    {"id": "NV2_X004", "tier": "Extreme Difficult", "cat": "Window: Cumulative", "db": "hr", "order": True, "q": "Compute cumulative salary per department ordered by hire date", "gold": "SELECT dept_id, name, SUM(salary) OVER (PARTITION BY dept_id ORDER BY hire_date ASC) FROM employees ORDER BY dept_id ASC, hire_date ASC"},
    {"id": "NV2_X005", "tier": "Extreme Difficult", "cat": "Window: Group Diff", "db": "university", "q": "Show how much above or below their department average each instructor earns", "gold": "SELECT name, salary - AVG(salary) OVER (PARTITION BY dept_id) FROM instructors"},
    {"id": "NV2_X006", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "university", "q": "Show the top two highest-paid instructors in each academic department", "gold": "SELECT dept_id, name, salary FROM (SELECT dept_id, name, salary, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rn FROM instructors) WHERE rn <= 2"},
    {"id": "NV2_X007", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "university", "strict_cols": True, "q": "What percentage of total university faculty payroll belongs to each department?", "gold": "SELECT d.dept_name, ROUND(100.0 * SUM(i.salary) / SUM(SUM(i.salary)) OVER (), 2) FROM departments d JOIN instructors i ON d.id = i.dept_id GROUP BY d.dept_name"},
    {"id": "NV2_X008", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "ecommerce", "order": True, "q": "Rank products from most expensive to least expensive using rank", "gold": "SELECT product_name, price, RANK() OVER (ORDER BY price DESC) FROM products ORDER BY price DESC"},
    {"id": "NV2_X009", "tier": "Extreme Difficult", "cat": "Window: LAG", "db": "ecommerce", "order": True, "q": "Show each order alongside the previous order's total amount ordered by order date", "gold": "SELECT id, order_date, total_amount, LAG(total_amount) OVER (ORDER BY order_date ASC, id ASC) FROM orders ORDER BY order_date ASC, id ASC"},
    {"id": "NV2_X010", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "ecommerce", "q": "Calculate each product's stock quantity as a percentage of total inventory", "gold": "SELECT product_name, ROUND(100.0 * stock_qty / SUM(stock_qty) OVER (), 2) FROM products"},
    {"id": "NV2_X011", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "banking", "q": "Find the single largest account by balance for each account type", "gold": "SELECT account_type, id, balance FROM (SELECT account_type, id, balance, ROW_NUMBER() OVER (PARTITION BY account_type ORDER BY balance DESC) AS rn FROM accounts) WHERE rn = 1"},
    {"id": "NV2_X012", "tier": "Extreme Difficult", "cat": "Window: Running Total", "db": "banking", "order": True, "q": "Calculate a running total of transaction amounts ordered by transaction date", "gold": "SELECT txn_date, amount, SUM(amount) OVER (ORDER BY txn_date ASC, id ASC) FROM transactions ORDER BY txn_date ASC, id ASC"},
    {"id": "NV2_X013", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "banking", "strict_cols": True, "q": "Show each branch's share percentage of total account balances", "gold": "SELECT b.branch_name, ROUND(100.0 * SUM(a.balance) / SUM(SUM(a.balance)) OVER (), 2) FROM branches b JOIN accounts a ON b.id = a.branch_id GROUP BY b.branch_name"},
    {"id": "NV2_X014", "tier": "Extreme Difficult", "cat": "Window: Latest Per Patient", "db": "healthcare", "q": "Find the earliest admission patient per gender using row numbers", "gold": "SELECT gender, name, admission_date FROM (SELECT gender, name, admission_date, ROW_NUMBER() OVER (PARTITION BY gender ORDER BY admission_date ASC) AS rn FROM patients) WHERE rn = 1"},
    {"id": "NV2_X015", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "healthcare", "order": True, "q": "Rank patients from oldest to youngest using dense rank", "gold": "SELECT name, age, DENSE_RANK() OVER (ORDER BY age DESC) FROM patients ORDER BY age DESC"},
    {"id": "NV2_X016", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "airlines", "q": "Show the single most expensive flight operated by each airline", "gold": "SELECT airline_id, flight_no, ticket_price FROM (SELECT airline_id, flight_no, ticket_price, ROW_NUMBER() OVER (PARTITION BY airline_id ORDER BY ticket_price DESC) AS rn FROM flights) WHERE rn = 1"},
    {"id": "NV2_X017", "tier": "Extreme Difficult", "cat": "Window: Group Diff", "db": "airlines", "q": "For each flight compute the difference between its ticket price and its airline's average ticket price", "gold": "SELECT flight_no, ticket_price - AVG(ticket_price) OVER (PARTITION BY airline_id) FROM flights"},
    {"id": "NV2_X018", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "cinema", "q": "Find the highest-grossing movie per genre", "gold": "SELECT genre, title, box_office FROM (SELECT genre, title, box_office, ROW_NUMBER() OVER (PARTITION BY genre ORDER BY box_office DESC) AS rn FROM movies) WHERE rn = 1"},
    {"id": "NV2_X019", "tier": "Extreme Difficult", "cat": "Window: LAG", "db": "cinema", "order": True, "q": "Display each movie's box office together with the preceding movie's box office ordered by release year", "gold": "SELECT title, box_office, LAG(box_office) OVER (ORDER BY release_year ASC, id ASC) FROM movies ORDER BY release_year ASC, id ASC"},
    {"id": "NV2_X020", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "cinema", "q": "Show each casting fee as a percentage of total casting fees across all actors", "gold": "SELECT role_name, ROUND(100.0 * fee / SUM(fee) OVER (), 2) FROM castings"},
    {"id": "NV2_X021", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "motorsport", "q": "Which driver set the fastest lap in each race?", "gold": "SELECT race_id, driver_id, fastest_lap_sec FROM (SELECT race_id, driver_id, fastest_lap_sec, ROW_NUMBER() OVER (PARTITION BY race_id ORDER BY fastest_lap_sec ASC) AS rn FROM race_results WHERE fastest_lap_sec IS NOT NULL) WHERE rn = 1"},
    {"id": "NV2_X022", "tier": "Extreme Difficult", "cat": "Window: Rank", "db": "motorsport", "order": True, "q": "Rank teams by total championships using dense rank", "gold": "SELECT team_name, championships, DENSE_RANK() OVER (ORDER BY championships DESC) FROM teams ORDER BY championships DESC"},
    {"id": "NV2_X023", "tier": "Extreme Difficult", "cat": "Window: Cumulative", "db": "enterprise_saas", "order": True, "q": "Compute the running cumulative employee count across organizations ordered by employee count", "gold": "SELECT org_name, employee_count, SUM(employee_count) OVER (ORDER BY employee_count ASC, id ASC) FROM organizations ORDER BY employee_count ASC, id ASC"},
    {"id": "NV2_X024", "tier": "Extreme Difficult", "cat": "Window: Top-K", "db": "enterprise_saas", "q": "Find the earliest joined user within each organization", "gold": "SELECT org_id, name, joined_date FROM (SELECT org_id, name, joined_date, ROW_NUMBER() OVER (PARTITION BY org_id ORDER BY joined_date ASC) AS rn FROM users) WHERE rn = 1"},
    {"id": "NV2_X025", "tier": "Extreme Difficult", "cat": "Window: Pct Share", "db": "enterprise_saas", "q": "Compute each organization's share percentage of total employees across all SaaS organizations", "gold": "SELECT org_name, ROUND(100.0 * employee_count / SUM(employee_count) OVER (), 2) FROM organizations"},

    # CTEs & MULTI-CTE ANALYTICS (20)
    {"id": "NV2_X026", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "hr", "q": "First compute each department's headcount, then show departments with more than one employee", "gold": "WITH dept_cnt AS (SELECT dept_id, COUNT(*) AS cnt FROM employees GROUP BY dept_id) SELECT d.dept_name, dc.cnt FROM dept_cnt dc JOIN departments d ON dc.dept_id = d.id WHERE dc.cnt > 1"},
    {"id": "NV2_X027", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "hr", "q": "Compare each department's average salary against the overall company average and list departments above average", "gold": "WITH dept_avg AS (SELECT dept_id, AVG(salary) AS da FROM employees GROUP BY dept_id), overall AS (SELECT AVG(salary) AS oa FROM employees) SELECT d.dept_name, dept_avg.da FROM dept_avg JOIN departments d ON dept_avg.dept_id = d.id CROSS JOIN overall WHERE dept_avg.da > overall.oa"},
    {"id": "NV2_X028", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "ecommerce", "q": "Compute total units sold per product first, then list products with at least 2 units sold", "gold": "WITH prod_sales AS (SELECT product_id, SUM(quantity) AS units FROM order_items GROUP BY product_id) SELECT p.product_name, ps.units FROM prod_sales ps JOIN products p ON ps.product_id = p.id WHERE ps.units >= 2"},
    {"id": "NV2_X029", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "ecommerce", "q": "Calculate each customer's average order amount and list customers above the overall average order value", "gold": "WITH cust_avg AS (SELECT customer_id, AVG(total_amount) AS ca FROM orders GROUP BY customer_id), overall AS (SELECT AVG(total_amount) AS oa FROM orders) SELECT c.name, cust_avg.ca FROM cust_avg JOIN customers c ON cust_avg.customer_id = c.id CROSS JOIN overall WHERE cust_avg.ca > overall.oa"},
    {"id": "NV2_X030", "tier": "Extreme Difficult", "cat": "CTE + Subquery", "db": "university", "q": "Which student has the second-highest total credits?", "gold": "SELECT name, tot_credits FROM students WHERE tot_credits < (SELECT MAX(tot_credits) FROM students) ORDER BY tot_credits DESC LIMIT 1"},
    {"id": "NV2_X031", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "university", "q": "Count enrollments per department and return the department with the most course enrollments", "gold": "WITH dept_enr AS (SELECT c.dept_id, COUNT(e.id) AS cnt FROM courses c JOIN enrollments e ON c.id = e.course_id GROUP BY c.dept_id) SELECT d.dept_name, de.cnt FROM dept_enr de JOIN departments d ON de.dept_id = d.id ORDER BY de.cnt DESC LIMIT 1"},
    {"id": "NV2_X032", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "banking", "q": "Compute net balance per customer across all accounts and return customers exceeding 40000", "gold": "WITH cust_bal AS (SELECT customer_id, SUM(balance) AS tot FROM accounts GROUP BY customer_id) SELECT c.name, cb.tot FROM cust_bal cb JOIN customers c ON cb.customer_id = c.id WHERE cb.tot > 40000"},
    {"id": "NV2_X033", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "banking", "q": "Compare each branch's total account balance against its total loans and list branches where balances exceed loans", "gold": "WITH br_bal AS (SELECT branch_id, SUM(balance) AS b_tot FROM accounts GROUP BY branch_id), br_loan AS (SELECT branch_id, SUM(loan_amount) AS l_tot FROM loans GROUP BY branch_id) SELECT b.branch_name FROM branches b JOIN br_bal bb ON b.id = bb.branch_id JOIN br_loan bl ON b.id = bl.branch_id WHERE bb.b_tot > bl.l_tot"},
    {"id": "NV2_X034", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "healthcare", "q": "Compute patient visit counts and prescription counts per doctor, returning doctors with both at least one appointment and one prescription", "gold": "WITH a_cnt AS (SELECT doctor_id, COUNT(*) AS ac FROM appointments GROUP BY doctor_id), p_cnt AS (SELECT doctor_id, COUNT(*) AS pc FROM prescriptions GROUP BY doctor_id) SELECT d.name FROM doctors d JOIN a_cnt ac ON d.id = ac.doctor_id JOIN p_cnt pc ON d.id = pc.doctor_id WHERE ac.ac >= 1 AND pc.pc >= 1"},
    {"id": "NV2_X035", "tier": "Extreme Difficult", "cat": "CTE + Order", "db": "airlines", "order": True, "q": "First sum baggage weight per passenger, then list the top two heaviest flyers", "gold": "WITH pax_bag AS (SELECT passenger_id, SUM(baggage_kg) AS bag FROM bookings GROUP BY passenger_id) SELECT p.full_name, pb.bag FROM pax_bag pb JOIN passengers p ON pb.passenger_id = p.id ORDER BY pb.bag DESC LIMIT 2"},
    {"id": "NV2_X036", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "airlines", "q": "Find airlines whose total flight miles exceed the average total miles per active airline", "gold": "WITH al_miles AS (SELECT airline_id, SUM(distance_miles) AS tot_m FROM flights GROUP BY airline_id), avg_m AS (SELECT AVG(tot_m) AS avg_al FROM al_miles) SELECT a.airline_name, am.tot_m FROM al_miles am JOIN airlines a ON am.airline_id = a.id CROSS JOIN avg_m WHERE am.tot_m > avg_m.avg_al"},
    {"id": "NV2_X037", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "cinema", "q": "Compute average audience rating per director and return the top-rated director", "gold": "WITH dir_r AS (SELECT director_id, AVG(rating) AS avg_r FROM movies GROUP BY director_id) SELECT d.name, dr.avg_r FROM dir_r dr JOIN directors d ON dr.director_id = d.id ORDER BY dr.avg_r DESC LIMIT 1"},
    {"id": "NV2_X038", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "cinema", "q": "Compare each film's box office against its casting payroll and list movies earning over 40 times their casting fee", "gold": "WITH cast_tot AS (SELECT movie_id, SUM(fee) / 1000000.0 AS fee_m FROM castings GROUP BY movie_id) SELECT m.title FROM movies m JOIN cast_tot ct ON m.id = ct.movie_id WHERE m.box_office > 40 * ct.fee_m"},
    {"id": "NV2_X039", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "motorsport", "q": "First calculate podium finishes per driver, then list drivers with at least 2 podiums", "gold": "WITH pod AS (SELECT driver_id, COUNT(*) AS cnt FROM race_results WHERE finish_position <= 3 GROUP BY driver_id) SELECT d.name, p.cnt FROM pod p JOIN drivers d ON p.driver_id = d.id WHERE p.cnt >= 2"},
    {"id": "NV2_X040", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "motorsport", "q": "Compute each driver's fastest lap average and list drivers faster than the overall average fastest lap", "gold": "WITH d_lap AS (SELECT driver_id, AVG(fastest_lap_sec) AS al FROM race_results WHERE fastest_lap_sec IS NOT NULL GROUP BY driver_id), o_lap AS (SELECT AVG(fastest_lap_sec) AS ol FROM race_results WHERE fastest_lap_sec IS NOT NULL) SELECT d.name, dl.al FROM d_lap dl JOIN drivers d ON dl.driver_id = d.id CROSS JOIN o_lap ol WHERE dl.al < ol.ol"},
    {"id": "NV2_X041", "tier": "Extreme Difficult", "cat": "CTE + Filter", "db": "enterprise_saas", "q": "Sum seats used per billing plan across active subscriptions and show plans using over 100 seats", "gold": "WITH plan_seats AS (SELECT plan_id, SUM(seats_used) AS tot_s FROM subscriptions WHERE status = 'Active' GROUP BY plan_id) SELECT p.plan_name, ps.tot_s FROM plan_seats ps JOIN plans p ON ps.plan_id = p.id WHERE ps.tot_s > 100"},
    {"id": "NV2_X042", "tier": "Extreme Difficult", "cat": "Multi-CTE", "db": "enterprise_saas", "q": "Count active users and open tickets per organization and show organizations having at least 1 unresolved ticket", "gold": "WITH open_t AS (SELECT org_id, COUNT(*) AS ot FROM support_tickets WHERE is_resolved = 0 GROUP BY org_id) SELECT o.org_name, ot.ot FROM open_t ot JOIN organizations o ON ot.org_id = o.id WHERE ot.ot >= 1"},
    {"id": "NV2_X043", "tier": "Extreme Difficult", "cat": "CTE + Subquery", "db": "banking", "q": "What is the second-largest account balance?", "gold": "SELECT MAX(balance) FROM accounts WHERE balance < (SELECT MAX(balance) FROM accounts)"},
    {"id": "NV2_X044", "tier": "Extreme Difficult", "cat": "CTE + Ratio", "db": "hr", "q": "Compute each job title's midpoint salary between minimum and maximum and show jobs whose midpoint exceeds 90000", "gold": "WITH job_mid AS (SELECT title, (min_salary + max_salary) / 2.0 AS mid FROM jobs) SELECT title, mid FROM job_mid WHERE mid > 90000"},
    {"id": "NV2_X045", "tier": "Extreme Difficult", "cat": "CTE + Join", "db": "cinema", "q": "Sum screening tickets per theater city and list cities selling over 1000 total tickets", "gold": "WITH city_tix AS (SELECT theater_city, SUM(tickets_sold) AS tot FROM screenings GROUP BY theater_city) SELECT theater_city, tot FROM city_tix WHERE tot > 1000"},

    # RELATIONAL DIVISION & UNIVERSAL QUANTIFIERS (15)
    {"id": "NV2_X046", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "cinema", "q": "Which actor appeared in every Drama movie?", "gold": "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id WHERE m.genre = 'Drama' GROUP BY a.id, a.name HAVING COUNT(DISTINCT m.id) = (SELECT COUNT(*) FROM movies WHERE genre = 'Drama')"},
    {"id": "NV2_X047", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "cinema", "q": "Which actor starred in every Comedy film?", "gold": "SELECT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id WHERE m.genre = 'Comedy' GROUP BY a.id, a.name HAVING COUNT(DISTINCT m.id) = (SELECT COUNT(*) FROM movies WHERE genre = 'Comedy')"},
    {"id": "NV2_X048", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "university", "q": "Find students who took every Physics course", "gold": "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id JOIN courses c ON e.course_id = c.id JOIN departments d ON c.dept_id = d.id WHERE d.dept_name = 'Physics' GROUP BY s.id, s.name HAVING COUNT(DISTINCT c.id) = (SELECT COUNT(*) FROM courses c2 JOIN departments d2 ON c2.dept_id = d2.id WHERE d2.dept_name = 'Physics')"},
    {"id": "NV2_X049", "tier": "Extreme Difficult", "cat": "Relational Division", "db": "motorsport", "q": "Which drivers raced in every race held in Japan?", "gold": "SELECT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id JOIN races r ON rr.race_id = r.id JOIN circuits c ON r.circuit_id = c.id WHERE c.country = 'Japan' GROUP BY d.id, d.name HAVING COUNT(DISTINCT r.id) = (SELECT COUNT(*) FROM races r2 JOIN circuits c2 ON r2.circuit_id = c2.id WHERE c2.country = 'Japan')"},
    {"id": "NV2_X050", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "motorsport", "q": "Find drivers who never failed to finish any race they entered (zero DNFs)", "gold": "SELECT DISTINCT d.name FROM drivers d JOIN race_results rr ON d.id = rr.driver_id GROUP BY d.id, d.name HAVING COUNT(rr.dnf_reason) = 0"},
    {"id": "NV2_X051", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "airlines", "q": "Which airlines have every single flight priced at least 800 dollars?", "gold": "SELECT a.airline_name FROM airlines a JOIN flights f ON a.id = f.airline_id GROUP BY a.id, a.airline_name HAVING MIN(f.ticket_price) >= 800"},
    {"id": "NV2_X052", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "airlines", "q": "Show passengers whose every booking weighed at least 25 kg in baggage", "gold": "SELECT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id GROUP BY p.id, p.full_name HAVING MIN(b.baggage_kg) >= 25"},
    {"id": "NV2_X053", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "ecommerce", "q": "Which customers always placed orders marked Delivered (never any non-delivered order)?", "gold": "SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name HAVING SUM(CASE WHEN o.status <> 'Delivered' THEN 1 ELSE 0 END) = 0"},
    {"id": "NV2_X054", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "healthcare", "q": "Which doctors have completed all of their appointments?", "gold": "SELECT doc.name FROM doctors doc JOIN appointments a ON doc.id = a.doctor_id GROUP BY doc.id, doc.name HAVING SUM(CASE WHEN a.status <> 'Completed' THEN 1 ELSE 0 END) = 0"},
    {"id": "NV2_X055", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "university", "q": "Find students who achieved an A in every course they enrolled in", "gold": "SELECT s.name FROM students s JOIN enrollments e ON s.id = e.student_id GROUP BY s.id, s.name HAVING SUM(CASE WHEN e.grade <> 'A' THEN 1 ELSE 0 END) = 0"},
    {"id": "NV2_X056", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "enterprise_saas", "q": "Which organizations have all their users marked active?", "gold": "SELECT o.org_name FROM organizations o JOIN users u ON o.id = u.org_id GROUP BY o.id, o.org_name HAVING MIN(u.is_active) = 1"},
    {"id": "NV2_X057", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "cinema", "q": "Which films scored higher in box office than every 2001 or earlier animation film?", "gold": "SELECT title FROM movies WHERE box_office > (SELECT MAX(box_office) FROM movies WHERE genre = 'Animation')"},
    {"id": "NV2_X058", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "banking", "q": "Find branches where every account holds at least 10000 dollars", "gold": "SELECT b.branch_name FROM branches b JOIN accounts a ON b.id = a.branch_id GROUP BY b.id, b.branch_name HAVING MIN(a.balance) >= 10000"},
    {"id": "NV2_X059", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "hr", "q": "Which employees earn more than every employee in Sales?", "gold": "SELECT name FROM employees WHERE salary > (SELECT MAX(e.salary) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE d.dept_name = 'Sales')"},
    {"id": "NV2_X060", "tier": "Extreme Difficult", "cat": "Universal Quantifier", "db": "enterprise_saas", "q": "Which billing plans cost more per month than both Starter and Growth combined?", "gold": "SELECT plan_name FROM plans WHERE monthly_price > (SELECT SUM(monthly_price) FROM plans WHERE plan_name IN ('Starter', 'Growth'))"},

    # TEMPORAL GROUPING, CONDITIONAL PIVOTS & STRING PARSING (20)
    {"id": "NV2_X061", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "ecommerce", "strict_cols": True, "order": True, "q": "Count how many orders were placed per month", "gold": "SELECT strftime('%Y-%m', order_date) AS ym, COUNT(*) FROM orders GROUP BY ym ORDER BY ym ASC"},
    {"id": "NV2_X062", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "enterprise_saas", "strict_cols": True, "order": True, "q": "How many users joined in each year?", "gold": "SELECT strftime('%Y', joined_date) AS yr, COUNT(*) FROM users GROUP BY yr ORDER BY yr ASC"},
    {"id": "NV2_X063", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "airlines", "strict_cols": True, "order": True, "q": "Count scheduled flights grouped by year and month", "gold": "SELECT strftime('%Y-%m', departure_date) AS ym, COUNT(*) FROM flights GROUP BY ym ORDER BY ym ASC"},
    {"id": "NV2_X064", "tier": "Extreme Difficult", "cat": "Temporal Group", "db": "cinema", "strict_cols": True, "order": True, "q": "How many screening tickets were sold per month?", "gold": "SELECT strftime('%Y-%m', show_date) AS ym, SUM(tickets_sold) FROM screenings GROUP BY ym ORDER BY ym ASC"},
    {"id": "NV2_X065", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "healthcare", "strict_cols": True, "q": "Count male versus female patients in the hospital", "gold": "SELECT SUM(CASE WHEN gender = 'Male' THEN 1 ELSE 0 END), SUM(CASE WHEN gender = 'Female' THEN 1 ELSE 0 END) FROM patients"},
    {"id": "NV2_X066", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "enterprise_saas", "strict_cols": True, "q": "For each organization count active users versus inactive users", "gold": "SELECT o.org_name, SUM(CASE WHEN u.is_active = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN u.is_active = 0 THEN 1 ELSE 0 END) FROM organizations o JOIN users u ON o.id = u.org_id GROUP BY o.id, o.org_name"},
    {"id": "NV2_X067", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "ecommerce", "strict_cols": True, "q": "For each customer count delivered orders versus non-delivered orders", "gold": "SELECT c.name, SUM(CASE WHEN o.status = 'Delivered' THEN 1 ELSE 0 END), SUM(CASE WHEN o.status <> 'Delivered' THEN 1 ELSE 0 END) FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name"},
    {"id": "NV2_X068", "tier": "Extreme Difficult", "cat": "Conditional Pivot", "db": "university", "strict_cols": True, "q": "Count 4-credit versus 3-credit courses within each department", "gold": "SELECT d.dept_name, SUM(CASE WHEN c.credits = 4 THEN 1 ELSE 0 END), SUM(CASE WHEN c.credits = 3 THEN 1 ELSE 0 END) FROM departments d JOIN courses c ON d.id = c.dept_id GROUP BY d.id, d.dept_name"},
    {"id": "NV2_X069", "tier": "Extreme Difficult", "cat": "Ratio Calculation", "db": "cinema", "q": "What percentage of all movies won an Oscar rounded to 2 decimal places?", "gold": "SELECT ROUND(100.0 * SUM(CASE WHEN oscar_won = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM movies"},
    {"id": "NV2_X070", "tier": "Extreme Difficult", "cat": "Ratio Calculation", "db": "ecommerce", "q": "What percentage of orders have been delivered rounded to 2 decimals?", "gold": "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'Delivered' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM orders"},
    {"id": "NV2_X071", "tier": "Extreme Difficult", "cat": "String Parsing", "db": "university", "q": "Extract the last word (surname) from every student's full name", "gold": "SELECT SUBSTR(name, INSTR(name, ' ') + 1) FROM students"},
    {"id": "NV2_X072", "tier": "Extreme Difficult", "cat": "String Parsing", "db": "airlines", "q": "Get only the first name of each passenger", "gold": "SELECT SUBSTR(full_name, 1, INSTR(full_name, ' ') - 1) FROM passengers"},
    {"id": "NV2_X073", "tier": "Extreme Difficult", "cat": "String Length", "db": "university", "order": True, "q": "Which course has the longest title?", "gold": "SELECT title FROM courses ORDER BY LENGTH(title) DESC LIMIT 1"},
    {"id": "NV2_X074", "tier": "Extreme Difficult", "cat": "String Digits", "db": "healthcare", "q": "Show prescriptions whose dosage starts with a digit", "gold": "SELECT medication, dosage FROM prescriptions WHERE dosage GLOB '[0-9]*'"},
    {"id": "NV2_X075", "tier": "Extreme Difficult", "cat": "String Words", "db": "university", "q": "Which course titles contain more than two words?", "gold": "SELECT title FROM courses WHERE LENGTH(title) - LENGTH(REPLACE(title, ' ', '')) + 1 > 2"},
    {"id": "NV2_X076", "tier": "Extreme Difficult", "cat": "Math Modulo", "db": "motorsport", "q": "Which drivers have an even car number?", "gold": "SELECT name, car_number FROM drivers WHERE car_number % 2 = 0"},
    {"id": "NV2_X077", "tier": "Extreme Difficult", "cat": "Math Spread", "db": "airlines", "strict_cols": True, "q": "Find the difference between highest and lowest booking price for each seat class", "gold": "SELECT seat_class, MAX(total_paid) - MIN(total_paid) FROM bookings GROUP BY seat_class"},
    {"id": "NV2_X078", "tier": "Extreme Difficult", "cat": "String Length", "db": "hr", "q": "Find employees whose name is shorter than 11 characters", "gold": "SELECT name FROM employees WHERE LENGTH(name) < 11"},
    {"id": "NV2_X079", "tier": "Extreme Difficult", "cat": "Date Decade", "db": "cinema", "q": "Which directors were born in the 1970s?", "gold": "SELECT name FROM directors WHERE birth_year BETWEEN 1970 AND 1979"},
    {"id": "NV2_X080", "tier": "Extreme Difficult", "cat": "Math & Agg", "db": "cinema", "q": "What is the average runtime in hours rounded to 2 decimal places across all movies?", "gold": "SELECT ROUND(AVG(duration_mins) / 60.0, 2) FROM movies"},

    # MULTI-HOP CORRELATED, CROSS-DB AUTO-ROUTING, ADVERSARIAL & EDGE LOGIC (20)
    {"id": "NV2_X081", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "university", "q": "Find students whose earned credits beat the average credits of their academic department", "gold": "SELECT s1.name FROM students s1 WHERE s1.tot_credits >= (SELECT AVG(s2.tot_credits) FROM students s2 WHERE s2.dept_id = s1.dept_id)"},
    {"id": "NV2_X082", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "airlines", "q": "Which passengers booked flights operated by airlines from their own nationality country?", "gold": "SELECT DISTINCT p.full_name FROM passengers p JOIN bookings b ON p.id = b.passenger_id JOIN flights f ON b.flight_id = f.id JOIN airlines a ON f.airline_id = a.id WHERE p.nationality = a.country"},
    {"id": "NV2_X083", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "cinema", "q": "Find actors whose nationality differs from the nationality of the director of a movie they starred in", "gold": "SELECT DISTINCT a.name FROM actors a JOIN castings c ON a.id = c.actor_id JOIN movies m ON c.movie_id = m.id JOIN directors d ON m.director_id = d.id WHERE a.country <> d.nationality"},
    {"id": "NV2_X084", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "motorsport", "q": "Which drivers drive for a team headquartered in their home country?", "gold": "SELECT d.name FROM drivers d JOIN teams t ON d.team_id = t.id WHERE d.nationality = t.base_country"},
    {"id": "NV2_X085", "tier": "Extreme Difficult", "cat": "Adversarial Auto-Route", "db": "auto", "expected_db": "enterprise_saas", "q": "Which users handle support tickets belonging to their own organization?", "gold": "SELECT DISTINCT u.name FROM users u JOIN support_tickets st ON u.id = st.assigned_user_id WHERE u.org_id = st.org_id"},
    {"id": "NV2_X086", "tier": "Extreme Difficult", "cat": "4-Hop Deep Join", "db": "motorsport", "q": "Find circuits where a Ferrari driver won first place", "gold": "SELECT DISTINCT c.circuit_name FROM circuits c JOIN races r ON c.id = r.circuit_id JOIN race_results rr ON r.id = rr.race_id JOIN drivers d ON rr.driver_id = d.id JOIN teams t ON d.team_id = t.id WHERE t.team_name = 'Scuderia Ferrari' AND rr.finish_position = 1"},
    {"id": "NV2_X087", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "airlines", "q": "Show passengers who have never flown on a cancelled flight", "gold": "SELECT full_name FROM passengers WHERE id NOT IN (SELECT b.passenger_id FROM bookings b JOIN flights f ON b.flight_id = f.id WHERE f.is_cancelled = 1 AND b.passenger_id IS NOT NULL)"},
    {"id": "NV2_X088", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "university", "q": "Which instructors teach in departments that do not offer any 3-credit courses?", "gold": "SELECT i.name FROM instructors i WHERE i.dept_id NOT IN (SELECT dept_id FROM courses WHERE credits = 3 AND dept_id IS NOT NULL)"},
    {"id": "NV2_X089", "tier": "Extreme Difficult", "cat": "Adversarial Negation", "db": "banking", "q": "List customers who never made a withdrawal transaction", "gold": "SELECT name FROM customers WHERE id NOT IN (SELECT a.customer_id FROM accounts a JOIN transactions t ON a.id = t.account_id WHERE t.txn_type = 'Withdrawal' AND a.customer_id IS NOT NULL)"},
    {"id": "NV2_X090", "tier": "Extreme Difficult", "cat": "Self-Join Comparison", "db": "enterprise_saas", "q": "Show users who joined later than their direct manager", "gold": "SELECT u.name FROM users u JOIN users m ON u.manager_id = m.id WHERE u.joined_date > m.joined_date"},
    {"id": "NV2_X091", "tier": "Extreme Difficult", "cat": "Multi-Hop Correlated", "db": "banking", "q": "Find accounts holding more than 1.5 times the average balance of accounts at the same branch", "gold": "SELECT a1.id, a1.balance FROM accounts a1 WHERE a1.balance > 1.5 * (SELECT AVG(a2.balance) FROM accounts a2 WHERE a2.branch_id = a1.branch_id)"},
    {"id": "NV2_X092", "tier": "Extreme Difficult", "cat": "Multi-Hop Having", "db": "ecommerce", "q": "Which customers spent more than 300 dollars across delivered orders in total?", "gold": "SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id WHERE o.status = 'Delivered' GROUP BY c.id, c.name HAVING SUM(o.total_amount) > 300"},
    {"id": "NV2_X093", "tier": "Extreme Difficult", "cat": "Dual-FK Country Diff", "db": "airlines", "q": "List flights that travel between two different countries", "gold": "SELECT f.flight_no FROM flights f JOIN airports orig ON f.origin_airport_id = orig.id JOIN airports dest ON f.dest_airport_id = dest.id WHERE orig.country <> dest.country"},
    {"id": "NV2_X094", "tier": "Extreme Difficult", "cat": "Cross-Table Compare", "db": "hr", "q": "Find employees whose salary changed or stayed identical relative to their latest entry in the salary history table", "gold": "SELECT e.name, e.salary FROM employees e JOIN salaries s ON e.id = s.emp_id WHERE e.salary = s.amount"},
    {"id": "NV2_X095", "tier": "Extreme Difficult", "cat": "Set Ops Union", "db": "cinema", "q": "Combine directors from the USA and actors from Canada into one deduplicated alphabetical list", "gold": "SELECT name FROM directors WHERE nationality = 'USA' UNION SELECT name FROM actors WHERE country = 'Canada' ORDER BY name ASC"},
    {"id": "NV2_X096", "tier": "Extreme Difficult", "cat": "Subquery Comparison", "db": "healthcare", "q": "Which patients were prescribed medicine by a doctor specializing in something containing Surgery?", "gold": "SELECT DISTINCT p.name FROM patients p JOIN prescriptions pr ON p.id = pr.patient_id JOIN doctors d ON pr.doctor_id = d.id WHERE d.specialty LIKE '%Surgery%'"},
    {"id": "NV2_X097", "tier": "Extreme Difficult", "cat": "Multi-Join Agg", "db": "ecommerce", "q": "Which customer wrote the highest total number of product reviews?", "gold": "SELECT c.name, COUNT(r.id) FROM customers c JOIN reviews r ON c.id = r.customer_id GROUP BY c.id, c.name ORDER BY COUNT(r.id) DESC LIMIT 1"},
    {"id": "NV2_X098", "tier": "Extreme Difficult", "cat": "Multi-Join Agg", "db": "cinema", "q": "Find genres having at least two movies AND an average rating above 8.0", "gold": "SELECT genre FROM movies GROUP BY genre HAVING COUNT(*) >= 2 AND AVG(rating) > 8.0"},
    {"id": "NV2_X099", "tier": "Extreme Difficult", "cat": "Adversarial Typos", "db": "airlines", "q": "Show Business class bookings by Gold or Platinm tier passngers", "gold": "SELECT b.id, p.full_name FROM bookings b JOIN passengers p ON b.passenger_id = p.id WHERE b.seat_class = 'Business' AND p.loyalty_tier IN ('Gold', 'Platinum')"},
    {"id": "NV2_X100", "tier": "Extreme Difficult", "cat": "4-Hop Deep Join", "db": "healthcare", "q": "Show hospital departments whose patients received Aspirin", "gold": "SELECT DISTINCT dep.dept_name FROM departments dep JOIN doctors doc ON dep.id = doc.dept_id JOIN prescriptions pr ON doc.id = pr.doctor_id WHERE pr.medication = 'Aspirin'"},
]

ALL_250_V2_CASES: List[Dict[str, Any]] = EASY_CASES + DIFFICULT_CASES + EXTREME_CASES


def validate_cases() -> None:
    assert len(EASY_CASES) == 50, f"Expected 50 Easy, got {len(EASY_CASES)}"
    assert len(DIFFICULT_CASES) == 100, f"Expected 100 Difficult, got {len(DIFFICULT_CASES)}"
    assert len(EXTREME_CASES) == 100, f"Expected 100 Extreme Difficult, got {len(EXTREME_CASES)}"
    assert len(ALL_250_V2_CASES) == 250, f"Expected 250 total, got {len(ALL_250_V2_CASES)}"

    ids = [c["id"] for c in ALL_250_V2_CASES]
    assert len(set(ids)) == 250, "Duplicate IDs detected"
    qs = [c["q"].strip().lower() for c in ALL_250_V2_CASES]
    assert len(set(qs)) == 250, "Duplicate questions detected inside v2"

    # Verify zero question overlap with eval_250_natural.py if present
    try:
        import eval_250_natural
        v1_qs = {c["q"].strip().lower() for c in eval_250_natural.ALL_250_CASES}
        overlap = set(qs) & v1_qs
        assert not overlap, f"Overlap with eval_250_natural.py: {overlap}"
    except ImportError:
        pass

    schemas = get_all_schemas()
    conns = {db: get_populated_database(db, sc) for db, sc in schemas.items()}
    broken, zero_rows = [], []
    try:
        for item in ALL_250_V2_CASES:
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
    print("[+] Validated 250 brand-new v2 cases (50 Easy, 100 Difficult, 100 Extreme Difficult): 0 overlap, 0 errors, 0 empty golds.", flush=True)


def run_eval(require_qwen: bool = False, brain1_only: bool = False, limit: int = 0) -> None:
    validate_cases()
    print("=" * 96, flush=True)
    print("  250-SAMPLE NATURAL-ENGLISH BENCHMARK v2 (50 EASY | 100 DIFFICULT | 100 EXTREME)", flush=True)
    print("=" * 96, flush=True)

    reset_ollama_call_stats()

    if brain1_only:
        import inference as _inf_mod
        import qwen_helper as _qh_mod
        _qh_mod._check_and_register_ollama = lambda: False
        _qh_mod.generate_qwen_sql_candidates = lambda *a, **kw: []
        _inf_mod.generate_qwen_sql_candidates = lambda *a, **kw: []
        qwen_ready = False
        print("[+] Brain #2 Ollama DISABLED (--brain1-only mode)", flush=True)
    else:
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

    ordered_cases = sorted(ALL_250_V2_CASES, key=lambda c: c["expected_db"] if c["db"] == "auto" else c["db"])
    if limit > 0:
        step = max(1, len(ordered_cases) // limit)
        eval_cases = ordered_cases[::step][:limit]
    else:
        eval_cases = ordered_cases
    total_eval = len(eval_cases)
    try:
        for idx, item in enumerate(eval_cases, 1):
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

            if idx % 10 == 0 or idx == total_eval:
                elapsed = time.time() - t0
                print(
                    f"[{idx:3d}/{total_eval} | {elapsed:5.1f}s] Passed: {passed}/{idx} ({100.0 * passed / idx:5.1f}%) | "
                    f"Failures: {len(failures)} | Qwen calls: {qwen_stats['triggered']}",
                    flush=True,
                )
    finally:
        for c in conns.values():
            c.close()

    total_s = time.time() - t0
    call_stats = get_ollama_call_stats()
    print("\n" + "=" * 96, flush=True)
    print(f"{total_eval} NATURAL-ENGLISH v2 SUMMARY (Strict EX): {passed}/{total_eval} PASSED ({100.0 * passed / total_eval:.1f}%) | {len(failures)} FAILED | {total_s:.1f}s", flush=True)
    print(f"Diagnostic Projection-Relaxed EX          : {relaxed_passed}/{total_eval} ({100.0 * relaxed_passed / total_eval:.1f}%)", flush=True)
    print("=" * 96, flush=True)
    for t_name in ("Easy", "Difficult", "Extreme Difficult"):
        st = tier_stats.get(t_name, {"total": 0, "pass": 0})
        pct = (100.0 * st["pass"] / st["total"]) if st["total"] else 0.0
        print(f"  {t_name:18s}: {st['pass']:3d}/{st['total']:3d} ({pct:5.1f}%)", flush=True)
    print("-" * 96, flush=True)
    print(f"  Engine Breakdown: Brain1-only={qwen_stats['brain1_pass']}/{qwen_stats['brain1_only']} passed | Qwen-escalated={qwen_stats['triggered_pass']}/{qwen_stats['triggered']} passed", flush=True)
    print(f"  Ollama Call Stats: calls={call_stats['calls']} | avg_sec={call_stats['avg_sec']:.3f}s | total_llm_sec={call_stats['total_sec']:.1f}s | truncated={call_stats['truncated_count']}", flush=True)
    if failures:
        log_path = write_eval_failures_jsonl("v2", failures)
        print(f"  Full JSONL Failure Log ({len(failures)} items): {log_path}", flush=True)
        print("\n  FIRST 15 FAILURES:", flush=True)
        for f in failures[:15]:
            print(f"    [{f['id']}] ({f['tier']} | {f['db']} | {f['src']}) {f['q']}", flush=True)
            print(f"        Reason: {f['reason']}", flush=True)
            print(f"        Pred:   {f['pred']}", flush=True)
            print(f"        Gold:   {f['gold']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="250-Sample Natural-English Text-to-SQL Benchmark v2")
    parser.add_argument("--validate", action="store_true", help="Only validate counts, uniqueness & gold SQL execution")
    parser.add_argument("--require-qwen", action="store_true", help="Abort if Ollama Brain #2 is unreachable")
    parser.add_argument("--brain1-only", action="store_true", help="Disable Brain #2 (Qwen) and evaluate Brain #1 alone")
    parser.add_argument("--limit", type=int, default=0, help="Run a stratified subset of N queries")
    args = parser.parse_args()
    if args.validate:
        validate_cases()
    else:
        run_eval(require_qwen=args.require_qwen, brain1_only=args.brain1_only, limit=args.limit)


if __name__ == "__main__":
    main()
