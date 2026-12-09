"""
train_qwen_qlora.py: De-biased Stage 4 QLoRA + Execution-Grounded DPO Fine-Tuning & GGUF Export Pipeline.

Replaces Spider-heavy training (which caused uppercase `T1/T2` style overfitting and `UNION` splitting)
with a de-biased 4-way SQLite training mix (~8,500-9,500 rows) formatted identically to
`qwen_helper._build_compact_schema_context` (including `Glossary:` and `UNIT SCALE:` blocks):
  1. BIRD-SQL via Hugging Face (`bird_limit=4000`, supplemented by local `merged_data.csv`)
  2. Open SQLite Synthetic (`gretelai/synthetic_text_to_sql` / `SQaLe`, `open_sqlite_limit=2000`)
  3. ~2,000-2,500 Execution-Verified Disjoint Synthetic Suite across 8 non-overlapping domains
     (`saas_billing`, `fleet_ops`, `hotel_stays`, `factory_qc`, `energy_grid`, `museum_archive`,
      `telecom_billing`, `retail_pos` — zero overlap with any benchmark DB) targeting all 5 clusters:
     multi-step CTEs/windows/ratios, universal quantifiers & division, correlated subqueries,
     natural-English Easy/Difficult shields, and safe anti-joins/self-joins/dual-FK/set-ops.
  4. Spider Hard / Extra Hard (`JOIN`/nested subquery/set-op/`HAVING` only, capped at <=10%)

Includes Stage 4A QLoRA SFT (`lr=8e-5`, `max_seq_len=2048`, `epochs=2`, effective batch `16`,
validation execution check) and Stage 4B Execution-Grounded DPO (`beta=0.1`, `lr=5e-6`, `r=8`).

Usage:
  python train_qwen_qlora.py --dry-run
  python train_qwen_qlora.py --use-hf --epochs 2 --lr 8e-5 --run-dpo
  python train_qwen_qlora.py --use-hf --llama-cpp-dir /path/to/llama.cpp --register-ollama
"""

import argparse
import ast
import csv
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import sqlglot
import sqlglot.expressions as exp

from data_generator import extract_multi_table_schema_from_sql
from database import execute_query
from qwen_helper import (
    DEFAULT_QWEN_DIR,
    _build_compact_schema_context,
    build_scale_hints,
    compute_col_stats,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_OUT = os.path.join(BASE_DIR, "checkpoints", "qwen_qlora_data")
DEFAULT_LORA_OUT = os.path.join(BASE_DIR, "checkpoints", "qwen_qlora_adapter")
DEFAULT_MERGED_OUT = os.path.join(BASE_DIR, "checkpoints", "qwen_qlora_merged_sft")
DEFAULT_DPO_MERGED_OUT = os.path.join(BASE_DIR, "checkpoints", "qwen_qlora_merged_dpo")
SFT_GGUF_FILENAME = "Qwen-2.5-Coder-1.5B-SQL-Writer-SFT.Q4_K_M.gguf"
DPO_GGUF_FILENAME = "Qwen-2.5-Coder-1.5B-SQL-Writer-SFT-DPO.Q4_K_M.gguf"

SYSTEM_PROMPT = (
    "You are an expert SQLite developer. Output ONLY one executable SQLite SQL query without markdown or explanation.\n"
    "Critical SQLite rules:\n"
    "1. Use ONLY exact table/column names and Joins listed in the schema. Never filter by the database name unless it is an actual value in a column.\n"
    "2. Inside `col NOT IN (SELECT fk FROM t ...)`, ALWAYS include `WHERE fk IS NOT NULL`.\n"
    "3. For correlated comparisons ('of their own department/team'), correlate with distinct outer/inner aliases (`WHERE e2.grp_id = e1.grp_id`).\n"
    "4. For top-K per group, use `ROW_NUMBER() OVER (PARTITION BY grp ORDER BY metric DESC) AS rn` and `WHERE rn <= K`, NOT global `LIMIT 1`.\n"
    "5. For 'classify/tag/label', ALWAYS use `CASE WHEN ... THEN ... ELSE ... END` (NEVER `UNION`). For 'including zero/even if none', use `LEFT JOIN` + `COUNT(child.id)` + `COALESCE(AVG/SUM(...), 0)`.\n"
    "6. For hierarchy 'does not report to any manager', use `WHERE manager_id IS NULL`. For universal quantifiers ('every/all X >= Y'), use `GROUP BY parent HAVING MIN(col) >= Y`.\n"
    "7. Use SQLite `LENGTH()`, `SUBSTR()`, `INSTR()`, `GLOB '*[0-9]*'`, `ROUND(100.0 * ..., 2)`, `strftime('%Y-%m', col)`, `OVER (...)`, `SUM(SUM(...)) OVER ()`, and `WITH cte AS (...)`.\n"
    "8. When asked 'Who / Which / List <entity>', select the human-readable name/title first (not bare IDs); include metrics when requested or ordering/aggregating."
)

_NON_SQLITE_RE = re.compile(
    r"\b(?:datediff|curdate|date_format|date_trunc|ilike|top\s+\d+\s+[*a-z]|show\s+tables|describe\s+|full\s+outer\s+join|qualify\s+|year\s*\(|month\s*\(|day\s*\(|extract\s*\(|string_agg\s*\(|array_agg\s*\(|charindex\s*\(|now\s*\()\b"
    r"|::[a-zA-Z_]+|\binterval\s+'",
    re.I,
)

# ---------------------------------------------------------------------------
# Disjoint Anti-Failure Schemas & Execution-Verified Pairs (0 overlap with eval DBs)
# ---------------------------------------------------------------------------
DISJOINT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "saas_billing": {
        "db_name": "saas_billing",
        "tables": {
            "workspaces": {
                "columns": [("id", "INTEGER"), ("ws_name", "TEXT"), ("plan_tier", "TEXT"), ("country", "TEXT"), ("created_date", "DATE")]
            },
            "team_members": {
                "columns": [("id", "INTEGER"), ("full_name", "TEXT"), ("ws_id", "INTEGER"), ("supervisor_id", "INTEGER"), ("monthly_cost", "REAL"), ("is_admin", "INTEGER")]
            },
            "invoices": {
                "columns": [("id", "INTEGER"), ("ws_id", "INTEGER"), ("amount_usd", "REAL"), ("seats_billed", "INTEGER"), ("issued_date", "DATE"), ("is_paid", "INTEGER")]
            },
        },
        "foreign_keys": {
            "team_members": [("workspaces", "ws_id", "id"), ("team_members", "supervisor_id", "id")],
            "invoices": [("workspaces", "ws_id", "id")],
        },
    },
    "fleet_ops": {
        "db_name": "fleet_ops",
        "tables": {
            "depots": {
                "columns": [("id", "INTEGER"), ("depot_city", "TEXT"), ("region", "TEXT"), ("capacity", "INTEGER")]
            },
            "vehicles": {
                "columns": [("id", "INTEGER"), ("plate_code", "TEXT"), ("depot_id", "INTEGER"), ("model_name", "TEXT"), ("odometer_km", "INTEGER"), ("service_year", "INTEGER")]
            },
            "trips": {
                "columns": [("id", "INTEGER"), ("vehicle_id", "INTEGER"), ("cargo_crates", "INTEGER"), ("fuel_usd", "REAL"), ("trip_date", "DATE"), ("driver_rating", "INTEGER")]
            },
        },
        "foreign_keys": {
            "vehicles": [("depots", "depot_id", "id")],
            "trips": [("vehicles", "vehicle_id", "id")],
        },
    },
    "hotel_stays": {
        "db_name": "hotel_stays",
        "tables": {
            "properties": {
                "columns": [("id", "INTEGER"), ("hotel_name", "TEXT"), ("city", "TEXT"), ("star_rating", "REAL"), ("base_rate", "REAL")]
            },
            "guests": {
                "columns": [("id", "INTEGER"), ("guest_name", "TEXT"), ("loyalty_tier", "TEXT"), ("age", "INTEGER")]
            },
            "stays": {
                "columns": [("id", "INTEGER"), ("property_id", "INTEGER"), ("guest_id", "INTEGER"), ("nights", "INTEGER"), ("total_bill", "REAL"), ("checkin_date", "DATE")]
            },
        },
        "foreign_keys": {
            "stays": [("properties", "property_id", "id"), ("guests", "guest_id", "id")],
        },
    },
    "factory_qc": {
        "db_name": "factory_qc",
        "tables": {
            "plants": {
                "columns": [("id", "INTEGER"), ("plant_name", "TEXT"), ("zone", "TEXT"), ("budget_millions", "REAL")]
            },
            "machines": {
                "columns": [("id", "INTEGER"), ("machine_code", "TEXT"), ("plant_id", "INTEGER"), ("temp_c", "REAL"), ("install_year", "INTEGER")]
            },
            "inspections": {
                "columns": [("id", "INTEGER"), ("machine_id", "INTEGER"), ("units_produced", "INTEGER"), ("defect_count", "INTEGER"), ("inspected_date", "DATE"), ("passed", "INTEGER")]
            },
        },
        "foreign_keys": {
            "machines": [("plants", "plant_id", "id")],
            "inspections": [("machines", "machine_id", "id")],
        },
    },
    "energy_grid": {
        "db_name": "energy_grid",
        "tables": {
            "substations": {
                "columns": [("id", "INTEGER"), ("station_name", "TEXT"), ("region", "TEXT"), ("capacity_mw", "REAL"), ("commission_year", "INTEGER")]
            },
            "transformers": {
                "columns": [("id", "INTEGER"), ("transformer_code", "TEXT"), ("substation_id", "INTEGER"), ("parent_transformer_id", "INTEGER"), ("kv_rating", "REAL"), ("load_pct", "REAL")]
            },
            "power_lines": {
                "columns": [("id", "INTEGER"), ("line_code", "TEXT"), ("from_substation_id", "INTEGER"), ("to_substation_id", "INTEGER"), ("length_km", "REAL"), ("voltage_kv", "INTEGER"), ("status", "TEXT")]
            },
            "grid_outages": {
                "columns": [("id", "INTEGER"), ("line_id", "INTEGER"), ("outage_date", "DATE"), ("duration_mins", "INTEGER"), ("customers_affected", "INTEGER"), ("is_resolved", "INTEGER")]
            },
        },
        "foreign_keys": {
            "transformers": [("substations", "substation_id", "id"), ("transformers", "parent_transformer_id", "id")],
            "power_lines": [("substations", "from_substation_id", "id"), ("substations", "to_substation_id", "id")],
            "grid_outages": [("power_lines", "line_id", "id")],
        },
    },
    "museum_archive": {
        "db_name": "museum_archive",
        "tables": {
            "galleries": {
                "columns": [("id", "INTEGER"), ("gallery_name", "TEXT"), ("wing", "TEXT"), ("floor_num", "INTEGER"), ("annual_grant_millions", "REAL")]
            },
            "curators": {
                "columns": [("id", "INTEGER"), ("curator_name", "TEXT"), ("gallery_id", "INTEGER"), ("mentor_id", "INTEGER"), ("salary_usd", "REAL"), ("start_date", "DATE")]
            },
            "artifacts": {
                "columns": [("id", "INTEGER"), ("accession_no", "TEXT"), ("title", "TEXT"), ("gallery_id", "INTEGER"), ("origin_era", "TEXT"), ("insured_value_k", "REAL"), ("acquired_year", "INTEGER")]
            },
            "exhibitions": {
                "columns": [("id", "INTEGER"), ("artifact_id", "INTEGER"), ("exhibit_date", "DATE"), ("visitor_count", "INTEGER"), ("ticket_revenue", "REAL"), ("curated_flag", "INTEGER")]
            },
        },
        "foreign_keys": {
            "curators": [("galleries", "gallery_id", "id"), ("curators", "mentor_id", "id")],
            "artifacts": [("galleries", "gallery_id", "id")],
            "exhibitions": [("artifacts", "artifact_id", "id")],
        },
    },
    "telecom_billing": {
        "db_name": "telecom_billing",
        "tables": {
            "cell_towers": {
                "columns": [("id", "INTEGER"), ("tower_code", "TEXT"), ("zone", "TEXT"), ("elevation_m", "INTEGER"), ("monthly_lease_usd", "REAL")]
            },
            "subscribers": {
                "columns": [("id", "INTEGER"), ("subscriber_name", "TEXT"), ("account_tier", "TEXT"), ("join_date", "DATE"), ("referrer_id", "INTEGER"), ("balance_due", "REAL")]
            },
            "mobile_plans": {
                "columns": [("id", "INTEGER"), ("plan_code", "TEXT"), ("category", "TEXT"), ("monthly_fee", "REAL"), ("data_cap_gb", "INTEGER")]
            },
            "usage_logs": {
                "columns": [("id", "INTEGER"), ("subscriber_id", "INTEGER"), ("tower_id", "INTEGER"), ("plan_id", "INTEGER"), ("billing_month", "DATE"), ("data_mb", "INTEGER"), ("call_mins", "INTEGER"), ("overage_fee", "REAL"), ("is_roaming", "INTEGER")]
            },
        },
        "foreign_keys": {
            "subscribers": [("subscribers", "referrer_id", "id")],
            "usage_logs": [("subscribers", "subscriber_id", "id"), ("cell_towers", "tower_id", "id"), ("mobile_plans", "plan_id", "id")],
        },
    },
    "retail_pos": {
        "db_name": "retail_pos",
        "tables": {
            "outlets": {
                "columns": [("id", "INTEGER"), ("outlet_name", "TEXT"), ("district", "TEXT"), ("opened_date", "DATE"), ("floor_sqm", "INTEGER"), ("monthly_rent_usd", "REAL")]
            },
            "cashiers": {
                "columns": [("id", "INTEGER"), ("cashier_name", "TEXT"), ("outlet_id", "INTEGER"), ("shift_lead_id", "INTEGER"), ("hourly_wage", "REAL"), ("hire_year", "INTEGER")]
            },
            "skus": {
                "columns": [("id", "INTEGER"), ("sku_code", "TEXT"), ("item_label", "TEXT"), ("category", "TEXT"), ("unit_cost", "REAL"), ("retail_price", "REAL")]
            },
            "pos_receipts": {
                "columns": [("id", "INTEGER"), ("outlet_id", "INTEGER"), ("cashier_id", "INTEGER"), ("sku_id", "INTEGER"), ("txn_timestamp", "DATE"), ("qty_sold", "INTEGER"), ("discount_pct", "REAL"), ("net_paid", "REAL"), ("is_refunded", "INTEGER")]
            },
        },
        "foreign_keys": {
            "cashiers": [("outlets", "outlet_id", "id"), ("cashiers", "shift_lead_id", "id")],
            "pos_receipts": [("outlets", "outlet_id", "id"), ("cashiers", "cashier_id", "id"), ("skus", "sku_id", "id")],
        },
    },
}

DISJOINT_GLOSSARY: Dict[str, List[str]] = {
    "saas_billing": [
        "team_members.supervisor_id: self-FK to team_members.id (NULL means top-level lead without a supervisor).",
        "invoices.is_paid: 1 = paid invoice, 0 = unpaid; invoices.seats_billed = billed license seat count.",
    ],
    "fleet_ops": [
        "vehicles.odometer_km: total vehicle distance in kilometers; depots.capacity: max truck bays.",
        "trips.driver_rating: integer 1..5 score (>= 4 counts as high/passing trip).",
    ],
    "hotel_stays": [
        "properties.base_rate: nightly room price in USD; guests.loyalty_tier: Platinum/Gold/Silver/Standard.",
        "stays.total_bill: total charged stay revenue in USD (pre-computed; use base_rate or SUM(stays.total_bill)).",
    ],
    "factory_qc": [
        "plants.budget_millions: stored already in MILLIONS (12.5 means $12.5M — compare against 15, never * 1000000).",
        "inspections.passed: 1 = passed QC, 0 = failed inspection.",
    ],
    "energy_grid": [
        "substations.capacity_mw: rated output in megawatts; power_lines links from_substation_id to to_substation_id.",
        "transformers.parent_transformer_id: self-FK to upstream transformer (NULL = root feeder); grid_outages.is_resolved: 1/0.",
    ],
    "museum_archive": [
        "galleries.annual_grant_millions: stored already in MILLIONS (compare > 5, never * 1000000).",
        "artifacts.insured_value_k: stored in THOUSANDS of USD (450.0 means $450k); curators.mentor_id: NULL = senior curator.",
    ],
    "telecom_billing": [
        "usage_logs.billing_month: YYYY-MM-DD month start; usage_logs.is_roaming: 1 = roaming, 0 = domestic.",
        "subscribers.referrer_id: self-FK to referring subscriber (NULL = organic signup); usage_logs.overage_fee: extra charges USD.",
    ],
    "retail_pos": [
        "pos_receipts.qty_sold: integer item count (use SUM(qty_sold) for total units sold, NOT COUNT(*)).",
        "pos_receipts.is_refunded: 1 = refunded, 0 = kept; cashiers.shift_lead_id: self-FK (NULL = shift lead).",
    ],
}

DISJOINT_SEED_DATA: Dict[str, Dict[str, List[Tuple[Any, ...]]]] = {
    "saas_billing": {
        "workspaces": [
            (1, "Northstar Labs", "Enterprise", "USA", "2021-03-12"),
            (2, "Kestrel Studio", "Pro", "Canada", "2022-07-04"),
            (3, "Orchid Cloud", "Starter", "UK", "2023-11-19"),
            (4, "Cobalt Works", "Enterprise", "Germany", "2020-05-01"),
        ],
        "team_members": [
            (1, "Maya Lin", 1, None, 120.0, 1),
            (2, "Evan Cole", 1, 1, 80.0, 0),
            (3, "Sara Kim", 1, 1, 80.0, 0),
            (4, "Liam Cruz", 2, None, 60.0, 1),
            (5, "Noah Park", 2, 4, 45.0, 0),
        ],
        "invoices": [
            (1, 1, 2400.0, 20, "2023-06-01", 1),
            (2, 1, 3000.0, 25, "2024-01-15", 1),
            (3, 2, 750.0, 10, "2023-08-20", 1),
            (4, 3, 180.0, 3, "2024-02-10", 0),
        ],
    },
    "fleet_ops": {
        "depots": [
            (1, "Denver", "West", 40),
            (2, "Austin", "South", 30),
            (3, "Boston", "East", 25),
        ],
        "vehicles": [
            (1, "TRK-101", 1, "Volvo FH", 145000, 2020),
            (2, "TRK-202", 1, "Scania R", 82000, 2022),
            (3, "TRK-303", 2, "Kenworth", 210000, 2019),
            (4, "TRK-404", 3, "Freightliner", 41000, 2023),
        ],
        "trips": [
            (1, 1, 120, 420.0, "2023-05-10", 5),
            (2, 1, 85, 310.0, "2023-09-14", 4),
            (3, 2, 60, 195.0, "2024-01-22", 5),
            (4, 3, 150, 580.0, "2023-11-03", 3),
        ],
    },
    "hotel_stays": {
        "properties": [
            (1, "Harbor Grand", "Seattle", 4.8, 320.0),
            (2, "Desert Inn", "Phoenix", 3.9, 140.0),
            (3, "Alpine Lodge", "Aspen", 4.9, 540.0),
            (4, "Metro Suites", "Boston", 4.1, 210.0),
        ],
        "guests": [
            (1, "Elena Rostova", "Gold", 34),
            (2, "Marcus Reed", "Silver", 47),
            (3, "Chloe Sato", "Platinum", 29),
            (4, "Owen Brooks", "Standard", 52),
        ],
        "stays": [
            (1, 1, 1, 3, 960.0, "2023-07-11"),
            (2, 3, 3, 5, 2700.0, "2023-12-20"),
            (3, 2, 2, 2, 280.0, "2024-02-05"),
            (4, 1, 3, 4, 1280.0, "2024-03-18"),
        ],
    },
    "factory_qc": {
        "plants": [
            (1, "North Foundry", "Midwest", 12.5),
            (2, "Pacific Assembly", "West", 28.0),
            (3, "Gulf Robotics", "South", 8.4),
        ],
        "machines": [
            (1, "M-900", 1, 72.5, 2021),
            (2, "M-905", 1, 91.2, 2020),
            (3, "M-410", 2, 64.0, 2022),
            (4, "M-820", 3, 88.6, 2023),
        ],
        "inspections": [
            (1, 1, 500, 4, "2023-06-15", 1),
            (2, 2, 420, 19, "2023-09-21", 0),
            (3, 3, 800, 2, "2024-01-11", 1),
            (4, 2, 390, 15, "2024-02-19", 0),
        ],
    },
    "energy_grid": {
        "substations": [
            (1, "Northwind Hydro Hub", "North", 480.0, 2016),
            (2, "Sunvalley Solar Array", "West", 310.0, 2021),
            (3, "Eastport Turbine Station", "East", 620.0, 2019),
            (4, "Highland Wind Relay", "North", 190.0, 2023),
            (5, "Coastal Backup Terminal", "South", 140.0, 2024),
        ],
        "transformers": [
            (1, "TX-101", 1, None, 230.0, 74.0),
            (2, "TX-102", 1, 1, 115.0, 88.5),
            (3, "TX-201", 2, None, 230.0, 62.0),
            (4, "TX-301", 3, None, 400.0, 91.0),
            (5, "TX-302", 3, 4, 138.0, 79.0),
            (6, "TX-401", 4, None, 115.0, 48.0),
        ],
        "power_lines": [
            (1, "LN-NW-E1", 1, 3, 145.5, 400, "Active"),
            (2, "LN-W-N2", 2, 1, 98.0, 230, "Active"),
            (3, "LN-E-S3", 3, 5, 210.0, 400, "Standby"),
            (4, "LN-N-W4", 4, 2, 64.0, 115, "Active"),
        ],
        "grid_outages": [
            (1, 1, "2023-07-14", 45, 1200, 1),
            (2, 1, "2024-01-09", 18, 450, 1),
            (3, 2, "2023-11-22", 120, 3800, 1),
            (4, 3, "2024-02-18", 240, 8400, 0),
        ],
    },
    "museum_archive": {
        "galleries": [
            (1, "Classical Sculpture Hall", "West Wing", 1, 8.5),
            (2, "Modern Digital Pavilion", "East Wing", 2, 14.2),
            (3, "Bronze Age Vault", "North Wing", 3, 6.0),
            (4, "East Asian Ceramics Studio", "South Wing", 4, 11.4),
            (5, "Conservation Annex", "West Wing", 2, 3.2),
        ],
        "curators": [
            (1, "Dr. Hannah Vance", 1, None, 98000.0, "2018-04-10"),
            (2, "Mateo Silva", 1, 1, 72000.0, "2021-09-01"),
            (3, "Nadia Al-Mansoor", 2, None, 112000.0, "2019-06-15"),
            (4, "Oliver Grant", 3, 3, 68000.0, "2022-11-20"),
            (5, "Claire Beaumont", 4, None, 104000.0, "2020-02-14"),
        ],
        "artifacts": [
            (1, "ACC-001", "Marble Nike Torso", 1, "Hellenistic", 850.0, 2005),
            (2, "ACC-002", "Kinetic Neon Array", 2, "Contemporary", 420.0, 2022),
            (3, "ACC-003", "Gilded Astrolabe Disk", 3, "Medieval", 610.0, 2012),
            (4, "ACC-004", "Celadon Lotus Vase", 4, "Song", 940.0, 2017),
            (5, "ACC-005", "Roman Coin Hoard", 1, "Imperial", 310.0, 2019),
            (6, "ACC-006", "Obsidian Ritual Blade", 3, "Bronze", 275.0, 2023),
        ],
        "exhibitions": [
            (1, 1, "2023-05-12", 4200, 38500.0, 1),
            (2, 2, "2023-09-18", 6800, 61200.0, 1),
            (3, 3, "2024-01-25", 3100, 27900.0, 1),
            (4, 1, "2024-03-04", 5100, 46800.0, 1),
            (5, 4, "2024-04-11", 7400, 68000.0, 0),
        ],
    },
    "telecom_billing": {
        "cell_towers": [
            (1, "TWR-NY-01", "Metro", 95, 4200.0),
            (2, "TWR-CO-02", "Mountain", 2850, 3100.0),
            (3, "TWR-TX-03", "Metro", 180, 3600.0),
            (4, "TWR-AK-04", "Remote", 620, 1950.0),
        ],
        "subscribers": [
            (1, "Rachel Zane", "Unlimited", "2020-08-15", None, 42.5),
            (2, "Devon Brooks", "Family", "2022-03-10", 1, 118.0),
            (3, "Tariq Hassan", "Standard", "2023-06-22", 1, 0.0),
            (4, "Mei Zhou", "Unlimited", "2021-11-04", None, 75.0),
            (5, "Lucas Weber", "Standard", "2024-01-19", 4, 15.0),
        ],
        "mobile_plans": [
            (1, "PLAN-BASIC", "Consumer", 35.0, 15),
            (2, "PLAN-PRO", "Business", 75.0, 100),
            (3, "PLAN-MAX", "Business", 110.0, 500),
            (4, "PLAN-LITE", "Consumer", 25.0, 5),
        ],
        "usage_logs": [
            (1, 1, 1, 2, "2024-01-01", 42000, 310, 0.0, 0),
            (2, 1, 3, 3, "2024-02-01", 89000, 540, 0.0, 1),
            (3, 2, 1, 1, "2024-01-01", 19500, 220, 25.0, 0),
            (4, 3, 2, 2, "2024-02-01", 31000, 180, 12.0, 1),
            (5, 4, 3, 3, "2024-02-01", 125000, 620, 0.0, 0),
        ],
    },
    "retail_pos": {
        "outlets": [
            (1, "Flagship Midtown Store", "Central", "2019-05-01", 1800, 18500.0),
            (2, "Harborview Market", "Waterfront", "2021-10-12", 950, 9200.0),
            (3, "Uptown Express", "North", "2022-08-20", 420, 5400.0),
            (4, "Airport Kiosk South", "Terminal", "2023-12-01", 180, 6800.0),
        ],
        "cashiers": [
            (1, "Monica Geller", 1, None, 28.5, 2019),
            (2, "Samir Patel", 1, 1, 21.0, 2022),
            (3, "Grace Kelly", 2, None, 26.0, 2021),
            (4, "Jake Peralta", 2, 3, 20.5, 2023),
            (5, "Amy Santiago", 3, None, 27.0, 2022),
        ],
        "skus": [
            (1, "SKU-101", "Ceramic Pour Over Dripper", "Kitchen", 14.0, 38.0),
            (2, "SKU-102", "Insulated Steel Flask", "Travel", 11.0, 29.0),
            (3, "SKU-201", "Mechanical Desk Lamp", "Lighting", 26.0, 74.0),
            (4, "SKU-301", "Linen Notebook", "Stationery", 4.5, 16.0),
        ],
        "pos_receipts": [
            (1, 1, 1, 1, "2024-01-12", 3, 0.0, 114.0, 0),
            (2, 1, 2, 3, "2024-01-18", 2, 10.0, 133.2, 0),
            (3, 2, 3, 2, "2024-02-02", 5, 0.0, 145.0, 0),
            (4, 2, 4, 1, "2024-02-14", 1, 0.0, 38.0, 1),
            (5, 3, 5, 3, "2024-02-20", 4, 5.0, 281.2, 0),
        ],
    },
}

# Targeted anti-failure queries over DISJOINT_SCHEMAS (all execution-verified at dataset build time)
ANTI_FAILURE_SEED_PAIRS: List[Tuple[str, str, str]] = [
    # 1. CASE WHEN classification (never split with UNION!)
    ("factory_qc", "Classify machines over 85 degrees as Overheating and others as Normal", "SELECT machine_code, CASE WHEN temp_c > 85 THEN 'Overheating' ELSE 'Normal' END FROM machines"),
    ("factory_qc", "Tag plants with budget_millions of at least 15 as Major else Regional", "SELECT plant_name, CASE WHEN budget_millions >= 15 THEN 'Major' ELSE 'Regional' END FROM plants"),
    ("hotel_stays", "Label properties priced at least 300 per night as Luxury and shorter-rate ones as Standard", "SELECT hotel_name, CASE WHEN base_rate >= 300 THEN 'Luxury' ELSE 'Standard' END FROM properties"),
    ("saas_billing", "Categorize workspaces on the Enterprise plan as Strategic and others as SelfServe", "SELECT ws_name, CASE WHEN plan_tier = 'Enterprise' THEN 'Strategic' ELSE 'SelfServe' END FROM workspaces"),
    # 2. LEFT JOIN + COUNT(child.id) + COALESCE(..., 0)
    ("saas_billing", "List every workspace and how many invoices it has including zero", "SELECT w.ws_name, COUNT(i.id) FROM workspaces w LEFT JOIN invoices i ON w.id = i.ws_id GROUP BY w.id, w.ws_name"),
    ("saas_billing", "Show every workspace and its total billed amount including zero if none", "SELECT w.ws_name, COALESCE(SUM(i.amount_usd), 0) FROM workspaces w LEFT JOIN invoices i ON w.id = i.ws_id GROUP BY w.id, w.ws_name"),
    ("fleet_ops", "List all depots and their vehicle count even if zero vehicles are stationed", "SELECT d.depot_city, COUNT(v.id) FROM depots d LEFT JOIN vehicles v ON d.id = v.depot_id GROUP BY d.id, d.depot_city"),
    ("hotel_stays", "Show each property and total revenue from stays including zero", "SELECT p.hotel_name, COALESCE(SUM(s.total_bill), 0) FROM properties p LEFT JOIN stays s ON p.id = s.property_id GROUP BY p.id, p.hotel_name"),
    ("factory_qc", "Display every machine along with its average units produced including zero if uninspected", "SELECT m.machine_code, COALESCE(AVG(i.units_produced), 0) FROM machines m LEFT JOIN inspections i ON m.id = i.machine_id GROUP BY m.id, m.machine_code"),
    # 3. Self-FK IS NULL vs direct reports + safe NOT IN
    ("saas_billing", "Which team members do not report to any supervisor?", "SELECT full_name FROM team_members WHERE supervisor_id IS NULL"),
    ("saas_billing", "Find team members who report directly to Maya Lin", "SELECT t.full_name FROM team_members t JOIN team_members s ON t.supervisor_id = s.id WHERE s.full_name = 'Maya Lin'"),
    ("hotel_stays", "List guests who have never booked any stay", "SELECT guest_name FROM guests WHERE id NOT IN (SELECT guest_id FROM stays WHERE guest_id IS NOT NULL)"),
    ("fleet_ops", "Which vehicles have no logged trips yet?", "SELECT plate_code FROM vehicles WHERE id NOT IN (SELECT vehicle_id FROM trips WHERE vehicle_id IS NOT NULL)"),
    # 4. SUM(qty) vs COUNT(*), scale/unit & DB-name non-filter discipline
    ("saas_billing", "How many total seats were billed across paid invoices?", "SELECT SUM(seats_billed) FROM invoices WHERE is_paid = 1"),
    ("fleet_ops", "How many cargo crates were transported across all trips in the fleet system?", "SELECT SUM(cargo_crates) FROM trips"),
    ("factory_qc", "List all plants across the factory qc database with budget over 10 million", "SELECT plant_name, budget_millions FROM plants WHERE budget_millions > 10"),
    ("hotel_stays", "Find guests at least 40 years old in the hotel stays database", "SELECT guest_name, age FROM guests WHERE age >= 40"),
    ("hotel_stays", "List properties with at least 4.5 star rating", "SELECT hotel_name, star_rating FROM properties WHERE star_rating >= 4.5"),
    # 5. Joined child HAVING + universal quantifier MIN() + inclusive dates
    ("saas_billing", "Find workspaces that employ at least 3 team members", "SELECT w.ws_name FROM workspaces w JOIN team_members tm ON w.id = tm.ws_id GROUP BY w.id, w.ws_name HAVING COUNT(tm.id) >= 3"),
    ("fleet_ops", "Find depots where every stationed vehicle has odometer_km at least 80000", "SELECT d.depot_city FROM depots d JOIN vehicles v ON d.id = v.depot_id GROUP BY d.id, d.depot_city HAVING MIN(v.odometer_km) >= 80000"),
    ("saas_billing", "Show workspaces created during or after 2022", "SELECT ws_name, created_date FROM workspaces WHERE created_date >= '2022-01-01'"),
    ("hotel_stays", "Find stays starting in July 2023", "SELECT id, checkin_date FROM stays WHERE checkin_date LIKE '2023-07%'"),
    # 6. Top-K per group, LAG(), CTE, percentage ratio, string parsing
    ("fleet_ops", "Find the two newest vehicles by service_year", "SELECT plate_code, service_year FROM vehicles ORDER BY service_year DESC LIMIT 2"),
    ("fleet_ops", "Show the single highest-mileage vehicle per depot", "SELECT depot_id, plate_code, odometer_km FROM (SELECT depot_id, plate_code, odometer_km, ROW_NUMBER() OVER (PARTITION BY depot_id ORDER BY odometer_km DESC) AS rn FROM vehicles) WHERE rn = 1"),
    ("factory_qc", "Show each inspection's units produced together with the preceding inspection ordered by date", "SELECT id, inspected_date, units_produced, LAG(units_produced) OVER (ORDER BY inspected_date ASC, id ASC) FROM inspections ORDER BY inspected_date ASC, id ASC"),
    ("saas_billing", "Calculate the percentage of invoices that are paid", "SELECT ROUND(100.0 * SUM(CASE WHEN is_paid = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM invoices"),
    ("saas_billing", "First sum amount_usd per workspace in a CTE, then show workspaces totaling over 2000", "WITH ws_tot AS (SELECT ws_id, SUM(amount_usd) AS tot FROM invoices GROUP BY ws_id) SELECT w.ws_name, wt.tot FROM ws_tot wt JOIN workspaces w ON wt.ws_id = w.id WHERE wt.tot > 2000"),
    ("hotel_stays", "Extract only the first name of each guest", "SELECT SUBSTR(guest_name, 1, INSTR(guest_name, ' ') - 1) FROM guests"),
    # 7. Targeted 6-family anti-failure reinforcement (universal quantifiers, correlated avg, group share, global running total, set ops, conditional counts)
    ("hotel_stays", "Find guests whose every stay lasted at least 3 nights", "SELECT g.guest_name FROM guests g JOIN stays s ON g.id = s.guest_id GROUP BY g.id, g.guest_name HAVING MIN(s.nights) >= 3"),
    ("factory_qc", "Which plants had zero failed inspections across all their machines?", "SELECT p.plant_name FROM plants p JOIN machines m ON p.id = m.plant_id JOIN inspections i ON m.id = i.machine_id GROUP BY p.id, p.plant_name HAVING MIN(i.passed) = 1"),
    ("hotel_stays", "Find properties priced above the average base rate of properties in their own city", "SELECT p1.hotel_name, p1.base_rate FROM properties p1 WHERE p1.base_rate > (SELECT AVG(p2.base_rate) FROM properties p2 WHERE p2.city = p1.city)"),
    ("saas_billing", "Show each workspace's share percentage of total billed amount", "SELECT w.ws_name, ROUND(100.0 * SUM(i.amount_usd) / SUM(SUM(i.amount_usd)) OVER (), 2) FROM workspaces w JOIN invoices i ON w.id = i.ws_id GROUP BY w.id, w.ws_name"),
    ("saas_billing", "Compute the overall running total of billed amounts ordered chronologically", "SELECT issued_date, amount_usd, SUM(amount_usd) OVER (ORDER BY issued_date ASC, id ASC) FROM invoices ORDER BY issued_date ASC, id ASC"),
    ("fleet_ops", "Count passed vs failed trips (rating >= 4 vs < 4) for each vehicle", "SELECT v.plate_code, SUM(CASE WHEN t.driver_rating >= 4 THEN 1 ELSE 0 END), SUM(CASE WHEN t.driver_rating < 4 THEN 1 ELSE 0 END) FROM vehicles v JOIN trips t ON v.id = t.vehicle_id GROUP BY v.id, v.plate_code"),
]


# Domain specs used to programmatically synthesize ~2,200+ execution-verified SQLite pairs
# across all 8 disjoint domains and all 5 evaluation failure clusters (zero eval DB overlap).
_DOMAIN_GEN_SPECS: List[Dict[str, Any]] = [
    {
        "db": "saas_billing",
        "parent": "workspaces", "p_noun": "workspaces", "p_sing": "workspace", "p_lbl": "ws_name", "p_grp": "plan_tier", "p_date": "created_date",
        "child": "team_members", "c_noun": "team members", "c_sing": "team member", "c_lbl": "full_name", "c_fk": "ws_id", "c_num": "monthly_cost", "c_flag": "is_admin", "c_self_fk": "supervisor_id",
        "fact": "invoices", "f_noun": "invoices", "f_sing": "invoice", "f_fk": "ws_id", "f_num": "amount_usd", "f_qty": "seats_billed", "f_date": "issued_date", "f_flag": "is_paid",
    },
    {
        "db": "fleet_ops",
        "parent": "depots", "p_noun": "depots", "p_sing": "depot", "p_lbl": "depot_city", "p_grp": "region", "p_num": "capacity",
        "child": "vehicles", "c_noun": "vehicles", "c_sing": "vehicle", "c_lbl": "plate_code", "c_fk": "depot_id", "c_num": "odometer_km", "c_year": "service_year", "c_str": "model_name",
        "fact": "trips", "f_noun": "trips", "f_sing": "trip", "f_fk": "vehicle_id", "f_num": "fuel_usd", "f_qty": "cargo_crates", "f_date": "trip_date", "f_score": "driver_rating",
    },
    {
        "db": "hotel_stays",
        "parent": "properties", "p_noun": "properties", "p_sing": "property", "p_lbl": "hotel_name", "p_grp": "city", "p_num": "base_rate", "p_score": "star_rating",
        "child": "guests", "c_noun": "guests", "c_sing": "guest", "c_lbl": "guest_name", "c_grp": "loyalty_tier", "c_age": "age",
        "fact": "stays", "f_noun": "stays", "f_sing": "stay", "f_fk": "property_id", "f_fk2": "guest_id", "f_num": "total_bill", "f_qty": "nights", "f_date": "checkin_date",
    },
    {
        "db": "factory_qc",
        "parent": "plants", "p_noun": "plants", "p_sing": "plant", "p_lbl": "plant_name", "p_grp": "zone", "p_num": "budget_millions",
        "child": "machines", "c_noun": "machines", "c_sing": "machine", "c_lbl": "machine_code", "c_fk": "plant_id", "c_num": "temp_c", "c_year": "install_year",
        "fact": "inspections", "f_noun": "inspections", "f_sing": "inspection", "f_fk": "machine_id", "f_num": "defect_count", "f_qty": "units_produced", "f_date": "inspected_date", "f_flag": "passed",
    },
    {
        "db": "energy_grid",
        "parent": "substations", "p_noun": "substations", "p_sing": "substation", "p_lbl": "station_name", "p_grp": "region", "p_num": "capacity_mw", "p_year": "commission_year",
        "child": "transformers", "c_noun": "transformers", "c_sing": "transformer", "c_lbl": "transformer_code", "c_fk": "substation_id", "c_num": "load_pct", "c_self_fk": "parent_transformer_id",
        "fact": "grid_outages", "f_noun": "grid outages", "f_sing": "outage", "f_fk": "line_id", "f_num": "customers_affected", "f_qty": "duration_mins", "f_date": "outage_date", "f_flag": "is_resolved",
        "bridge": "power_lines", "b_lbl": "line_code", "b_fk1": "from_substation_id", "b_fk2": "to_substation_id",
    },
    {
        "db": "museum_archive",
        "parent": "galleries", "p_noun": "galleries", "p_sing": "gallery", "p_lbl": "gallery_name", "p_grp": "wing", "p_num": "annual_grant_millions", "p_floor": "floor_num",
        "child": "curators", "c_noun": "curators", "c_sing": "curator", "c_lbl": "curator_name", "c_fk": "gallery_id", "c_num": "salary_usd", "c_self_fk": "mentor_id", "c_date": "start_date",
        "child2": "artifacts", "c2_noun": "artifacts", "c2_sing": "artifact", "c2_lbl": "title", "c2_fk": "gallery_id", "c2_grp": "origin_era", "c2_num": "insured_value_k",
        "fact": "exhibitions", "f_noun": "exhibitions", "f_sing": "exhibition", "f_fk": "artifact_id", "f_num": "ticket_revenue", "f_qty": "visitor_count", "f_date": "exhibit_date", "f_flag": "curated_flag",
    },
    {
        "db": "telecom_billing",
        "parent": "mobile_plans", "p_noun": "mobile plans", "p_sing": "mobile plan", "p_lbl": "plan_code", "p_grp": "category", "p_num": "monthly_fee", "p_qty": "data_cap_gb",
        "child": "subscribers", "c_noun": "subscribers", "c_sing": "subscriber", "c_lbl": "subscriber_name", "c_grp": "account_tier", "c_num": "balance_due", "c_date": "join_date", "c_self_fk": "referrer_id",
        "fact": "usage_logs", "f_noun": "usage logs", "f_sing": "usage log", "f_fk": "subscriber_id", "f_fk_plan": "plan_id", "f_num": "overage_fee", "f_qty": "data_mb", "f_date": "billing_month", "f_flag": "is_roaming",
    },
    {
        "db": "retail_pos",
        "parent": "outlets", "p_noun": "outlets", "p_sing": "outlet", "p_lbl": "outlet_name", "p_grp": "district", "p_num": "monthly_rent_usd", "p_qty": "floor_sqm", "p_date": "opened_date",
        "child": "cashiers", "c_noun": "cashiers", "c_sing": "cashier", "c_lbl": "cashier_name", "c_fk": "outlet_id", "c_num": "hourly_wage", "c_year": "hire_year", "c_self_fk": "shift_lead_id",
        "child2": "skus", "c2_noun": "SKUs", "c2_sing": "SKU", "c2_lbl": "item_label", "c2_grp": "category", "c2_num": "retail_price",
        "fact": "pos_receipts", "f_noun": "receipts", "f_sing": "receipt", "f_fk": "outlet_id", "f_fk2": "cashier_id", "f_fk3": "sku_id", "f_num": "net_paid", "f_qty": "qty_sold", "f_date": "txn_timestamp", "f_flag": "is_refunded",
    },
]


def _pick_live_thresholds(conn: sqlite3.Connection, table: str, col: str) -> List[Any]:
    """Extracts realistic min/mid/max numeric or string values from a seeded table."""
    try:
        vals = [r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY {col}").fetchall()]
        return vals
    except Exception:
        return []


def _generate_disjoint_synthetic_pairs(conns: Dict[str, sqlite3.Connection], target_count: int = 2300) -> List[Tuple[str, str, str]]:
    """
    Generates ~2,000-2,500 execution-verified SQLite `(db_key, question, sql)` pairs across all 8 disjoint domains,
    covering CTEs, multi-CTEs, windows, universal quantifiers, relational division, correlated subqueries,
    Easy/Difficult natural-English paraphrasing, safe anti-joins, self-joins, dual-FK joins, and ratios.
    """
    raw_pairs: List[Tuple[str, str, str]] = []

    def _emit(db: str, q_variants: List[str], sql: str, allow_empty: bool = False):
        valid_sql = _validate_sqlite_sql(sql)
        if not valid_sql:
            return
        ok, _, rows, _ = execute_query(conns[db], valid_sql, read_only=True)
        if not ok:
            return
        if not allow_empty and len(rows) == 0:
            return
        for qv in q_variants:
            raw_pairs.append((db, qv, valid_sql))

    for sp in _DOMAIN_GEN_SPECS:
        db = sp["db"]
        conn = conns[db]
        p, pl, pg = sp["parent"], sp["p_lbl"], sp.get("p_grp")
        pn, ps = sp["p_noun"], sp["p_sing"]
        pnum = sp.get("p_num")
        c, cl, cn_n, cs = sp.get("child"), sp.get("c_lbl"), sp.get("c_noun"), sp.get("c_sing")
        cfk, cnum, cflag, csfk = sp.get("c_fk"), sp.get("c_num"), sp.get("c_flag"), sp.get("c_self_fk")
        cgrp = sp.get("c_grp")
        f, fn, fs = sp["fact"], sp["f_noun"], sp["f_sing"]
        ffk, fnum, fqty, fdt, fflag = sp["f_fk"], sp["f_num"], sp["f_qty"], sp["f_date"], sp.get("f_flag")

        # --- CLUSTER 4: Scalar totals vs per-group, sorting DESC/ASC, LIKE patterns, string funcs, Easy guards ---
        if pnum:
            pvals = _pick_live_thresholds(conn, p, pnum)
            if pvals:
                mid = pvals[len(pvals) // 2]
                _emit(db, [
                    f"What is the combined {pnum} of every {ps}?",
                    f"Calculate the total {pnum} across all {pn} in {db}",
                    f"Find the grand total sum of {pnum} across every {ps}",
                    f"Compute SUM({pnum}) for all {pn} combined",
                ], f"SELECT SUM({pnum}) FROM {p}")
                _emit(db, [
                    f"What is the average {pnum} across all {pn}?",
                    f"Find the mean {pnum} of every {ps}",
                    f"Compute the overall average {pnum} in {p}",
                ], f"SELECT AVG({pnum}) FROM {p}")
                _emit(db, [
                    f"List {pn} with {pnum} at least {mid}",
                    f"Show every {ps} whose {pnum} is {mid} or higher",
                    f"Find all {db} {pn} where {pnum} >= {mid}",
                    f"Which {pn} have {pnum} of {mid} or more?",
                ], f"SELECT {pl}, {pnum} FROM {p} WHERE {pnum} >= {mid}")
                _emit(db, [
                    f"Show {pn} with {pnum} at most {mid}",
                    f"List every {ps} whose {pnum} is {mid} or lower",
                    f"Find {pn} costing or rated no more than {mid} on {pnum}",
                ], f"SELECT {pl}, {pnum} FROM {p} WHERE {pnum} <= {mid}")
                _emit(db, [
                    f"Rank {pn} by {pnum} from largest to smallest",
                    f"List {pn} ordered by {pnum} from highest to lowest along with their {pnum}",
                    f"Sort {pn} from highest {pnum} to lowest",
                    f"Display {pn} ranked from most {pnum} to fewest",
                ], f"SELECT {pl}, {pnum} FROM {p} ORDER BY {pnum} DESC")
                _emit(db, [
                    f"List {pn} by {pnum} from smallest to largest",
                    f"Sort all {pn} from lowest {pnum} to highest",
                    f"Show {pn} sorted ascending by {pnum}",
                ], f"SELECT {pl}, {pnum} FROM {p} ORDER BY {pnum} ASC")
                _emit(db, [
                    f"Show the top 2 {pn} with highest {pnum}",
                    f"List the two {pn} having the largest {pnum}",
                    f"Which 2 {pn} lead by {pnum}?",
                ], f"SELECT {pl}, {pnum} FROM {p} ORDER BY {pnum} DESC LIMIT 2")
                _emit(db, [
                    f"Show the bottom 2 {pn} by {pnum}",
                    f"List the two {pn} with the lowest {pnum}",
                ], f"SELECT {pl}, {pnum} FROM {p} ORDER BY {pnum} ASC LIMIT 2")
                # Scale-unit phrase test (millions / thousands)
                if "millions" in pnum:
                    _emit(db, [
                        f"List {pn} with {pnum} exceeding {mid} million",
                        f"Which {pn} in {db} have over {mid} million in {pnum}?",
                    ], f"SELECT {pl}, {pnum} FROM {p} WHERE {pnum} > {mid}")
                # Case-when classification (NEVER UNION)
                _emit(db, [
                    f"Classify {pn} with {pnum} >= {mid} as High and others as Standard",
                    f"Tag each {ps} having {pnum} at least {mid} as TierA else TierB",
                    f"Label {pn} as Major when {pnum} >= {mid} otherwise Minor",
                ], f"SELECT {pl}, CASE WHEN {pnum} >= {mid} THEN 'High' ELSE 'Standard' END FROM {p}")
                if pg:
                    # Correlated above/below group average (Cluster 3)
                    _emit(db, [
                        f"Find {pn} whose {pnum} exceeds the average {pnum} of their own {pg}",
                        f"Show {pn} with {pnum} strictly above the {pg} average",
                        f"Which {pn} have higher {pnum} than average for their {pg}?",
                    ], f"SELECT p1.{pl}, p1.{pnum} FROM {p} p1 WHERE p1.{pnum} > (SELECT AVG(p2.{pnum}) FROM {p} p2 WHERE p2.{pg} = p1.{pg})")
                    _emit(db, [
                        f"Find {pn} whose {pnum} is below the average {pnum} of their own {pg}",
                        f"List {pn} with {pnum} less than the mean {pnum} in the same {pg}",
                    ], f"SELECT p1.{pl}, p1.{pnum} FROM {p} p1 WHERE p1.{pnum} < (SELECT AVG(p2.{pnum}) FROM {p} p2 WHERE p2.{pg} = p1.{pg})")
                    # Window top-K per group & RANK() & DENSE_RANK() (Cluster 1)
                    _emit(db, [
                        f"Find the single largest {ps} by {pnum} within each {pg}",
                        f"For each {pg}, show the top {ps} ordered by {pnum} descending",
                        f"Which {ps} has the highest {pnum} in each {pg} using ROW_NUMBER()?",
                    ], f"SELECT {pg}, {pl}, {pnum} FROM (SELECT {pg}, {pl}, {pnum}, ROW_NUMBER() OVER (PARTITION BY {pg} ORDER BY {pnum} DESC) AS rn FROM {p}) WHERE rn = 1")
                    _emit(db, [
                        f"Rank {pn} by {pnum} descending within each {pg} using RANK()",
                        f"Compute RANK() OVER PARTITION BY {pg} ordered by {pnum} descending for {pn}",
                    ], f"SELECT {pl}, {pnum}, RANK() OVER (PARTITION BY {pg} ORDER BY {pnum} DESC) AS rnk FROM {p}")
                    _emit(db, [
                        f"Assign DENSE_RANK to {pn} ordered by {pnum} descending within each {pg}",
                    ], f"SELECT {pl}, {pnum}, DENSE_RANK() OVER (PARTITION BY {pg} ORDER BY {pnum} DESC) AS drnk FROM {p}")
                    # Group share % with SUM() OVER () (Cluster 1)
                    _emit(db, [
                        f"Show each {pg}'s percentage share of total {pnum}",
                        f"Compute percentage share of {pnum} grouped by {pg}",
                        f"What percentage of total {pnum} comes from each {pg}?",
                    ], f"SELECT {pg}, ROUND(100.0 * SUM({pnum}) / SUM(SUM({pnum})) OVER (), 2) FROM {p} GROUP BY {pg}")
                    _emit(db, [
                        f"Show each {ps} whose {pnum} total per {pg} exceeds the average {pg} average",
                        f"Find {pg} groups where average {pnum} beats overall average {pnum}",
                    ], f"SELECT {pg}, AVG({pnum}) FROM {p} GROUP BY {pg} HAVING AVG({pnum}) > (SELECT AVG({pnum}) FROM {p})")

        # String functions: longest label, multi-word titles, LIKE wildcards, SUBSTR/INSTR
        _emit(db, [
            f"Which {ps} has the longest {pl}?",
            f"Find the {ps} whose {pl} contains the most characters",
        ], f"SELECT {pl} FROM {p} ORDER BY LENGTH({pl}) DESC LIMIT 1")
        _emit(db, [
            f"Which {pn} have a {pl} with more than two words?",
            f"Find {pn} whose {pl} has strictly over 2 space-separated words",
        ], f"SELECT {pl} FROM {p} WHERE LENGTH({pl}) - LENGTH(REPLACE({pl}, ' ', '')) + 1 > 2")
        # Pick live string literal comparisons & LIKE letters from seeded names
        p_lbls = _pick_live_thresholds(conn, p, pl)
        if p_lbls:
            sample_lbl = str(p_lbls[0])
            ch_mid = next((ch.lower() for ch in sample_lbl if ch.isalpha()), "a")
            ch_end = next((ch.lower() for ch in reversed(sample_lbl) if ch.isalpha()), "e")
            _emit(db, [
                f"Find {pn} whose {pl} includes the letter {ch_mid}",
                f"Show {pn} where {pl} contains {ch_mid}",
            ], f"SELECT {pl} FROM {p} WHERE {pl} LIKE '%{ch_mid}%'")
            _emit(db, [
                f"Find {pn} whose {pl} includes the letter {ch_mid} or ends with {ch_end}",
                f"Show {pn} where {pl} contains '{ch_mid}' or ends with '{ch_end}'",
            ], f"SELECT {pl} FROM {p} WHERE {pl} LIKE '%{ch_mid}%' OR {pl} LIKE '%{ch_end}'")
            if pnum and len(p_lbls) >= 3:
                anchor = str(p_lbls[1]).replace("'", "''")
                _emit(db, [
                    f"Which {pn} have a higher {pnum} than {anchor}?",
                    f"Find {pn} with {pnum} exceeding that of {anchor}",
                    f"Show {pn} whose {pnum} beats {anchor}",
                ], f"SELECT {pl} FROM {p} WHERE {pnum} > (SELECT {pnum} FROM {p} WHERE {pl} = '{anchor}')")

        # Parent ordinal floor filter
        if sp.get("p_floor"):
            fl_c = sp["p_floor"]
            _emit(db, [
                f"Which {pn} sit above the second floor?",
                f"Find {pn} located above floor 2",
                f"List {pn} on floors higher than 2",
            ], f"SELECT {pl} FROM {p} WHERE {fl_c} > 2")

        # Parent-child patterns (Cluster 2, Cluster 4 LEFT JOIN + COALESCE, Cluster 5 Anti-Join & Self-FK)
        if c and cfk:
            _emit(db, [
                f"List every {ps} and its count of {cn_n} including zero if none",
                f"Show all {pn} along with how many {cn_n} belong to each even if zero",
                f"Display every {ps} and total {cs} count including empty {pn}",
            ], f"SELECT p.{pl}, COUNT(c.id) FROM {p} p LEFT JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl}")
            _emit(db, [
                f"Which {pn} have no {cn_n} yet?",
                f"List all {pn} without any linked {cn_n}",
                f"Find {pn} that do not have any {cs} assigned",
            ], f"SELECT {pl} FROM {p} WHERE id NOT IN (SELECT {cfk} FROM {c} WHERE {cfk} IS NOT NULL)")
            _emit(db, [
                f"List {pn} having at least 2 {cn_n}",
                f"Which {pn} have 2 or more {cn_n}?",
                f"Show {pn} with at least two {cn_n}",
            ], f"SELECT p.{pl} FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING COUNT(c.id) >= 2")
            if cnum:
                _emit(db, [
                    f"Show every {ps} and its total {cnum} across {cn_n} including zero if none",
                    f"List each {ps} and total {cnum} with 0 for unmatched {pn}",
                ], f"SELECT p.{pl}, COALESCE(SUM(c.{cnum}), 0) FROM {p} p LEFT JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl}")
                _emit(db, [
                    f"Show every {ps} and average {cnum} across {cn_n} including zero if none",
                    f"Display all {pn} ranked from highest average {cnum} to lowest",
                ], f"SELECT p.{pl}, COALESCE(AVG(c.{cnum}), 0) FROM {p} p LEFT JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} ORDER BY COALESCE(AVG(c.{cnum}), 0) DESC")
                _emit(db, [
                    f"Display {pn} ranked from highest average {cs} {cnum} to lowest along with that average",
                    f"List {pn} sorted by average {cnum} descending with their average",
                ], f"SELECT p.{pl}, AVG(c.{cnum}) FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} ORDER BY AVG(c.{cnum}) DESC")
                # Cluster 2 Universal Quantifiers: HAVING MIN(c.cnum) >= th
                c_vals = _pick_live_thresholds(conn, c, cnum)
                if c_vals:
                    th_lo = c_vals[0]
                    th_hi = c_vals[-1]
                    _emit(db, [
                        f"Find {pn} where every {cs} has {cnum} at least {th_lo}",
                        f"Which {pn} have all {cn_n} carrying {cnum} >= {th_lo}?",
                        f"Show {pn} all of whose {cn_n} have {cnum} of {th_lo} or more",
                    ], f"SELECT p.{pl} FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING MIN(c.{cnum}) >= {th_lo}")
                    _emit(db, [
                        f"Find {pn} where every {cs} has {cnum} at most {th_hi}",
                        f"Which {pn} have all {cn_n} kept at or below {th_hi} {cnum}?",
                    ], f"SELECT p.{pl} FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING MAX(c.{cnum}) <= {th_hi}")
                    # Contrast: top-level entity filter ("Show every <child> who has <num> >= mid") — NOT HAVING!
                    th_mid = c_vals[len(c_vals) // 2]
                    _emit(db, [
                        f"Show every {cs} who has {cnum} of at least {th_mid}",
                        f"List every {db} {cs} where {cnum} >= {th_mid}",
                    ], f"SELECT {cl} FROM {c} WHERE {cnum} >= {th_mid}")
                # Correlated within parent FK (Cluster 3)
                _emit(db, [
                    f"Find {cn_n} whose {cnum} exceeds the average {cnum} of their own {ps}",
                    f"Show {cn_n} with {cnum} above their own {ps} average",
                ], f"SELECT c1.{cl}, c1.{cnum} FROM {c} c1 WHERE c1.{cnum} > (SELECT AVG(c2.{cnum}) FROM {c} c2 WHERE c2.{cfk} = c1.{cfk})")
                # Top-K child per parent FK (Cluster 1)
                _emit(db, [
                    f"Find the single highest-{cnum} {cs} per {ps}",
                    f"Within each {ps}, show the top {cs} by {cnum}",
                    f"List the top-ranked {cs} by {cnum} for each {ps} using ROW_NUMBER()",
                ], f"SELECT {cfk}, {cl}, {cnum} FROM (SELECT {cfk}, {cl}, {cnum}, ROW_NUMBER() OVER (PARTITION BY {cfk} ORDER BY {cnum} DESC) AS rn FROM {c}) WHERE rn = 1")
                # CTE total per parent + join back for parent name (Cluster 1 — fixes NV2_X035 style ID leaks)
                _emit(db, [
                    f"First compute total {cnum} per {ps} in a CTE, then list the top 2 {pn} by that total",
                    f"Using a CTE, aggregate {cnum} per {cfk} and return top 2 {pl} descending",
                ], f"WITH tot_c AS (SELECT {cfk}, SUM({cnum}) AS tot FROM {c} GROUP BY {cfk}) SELECT p.{pl}, tc.tot FROM tot_c tc JOIN {p} p ON tc.{cfk} = p.id ORDER BY tc.tot DESC LIMIT 2")
                # Child-group above average child-group total (Cluster 3 / NV2_X036)
                _emit(db, [
                    f"Find {pn} whose total {cnum} exceeds the average total {cnum} across active {pn}",
                    f"Which {pn} have summed {cnum} above average group sum?",
                ], f"WITH g AS (SELECT {cfk}, SUM({cnum}) AS s FROM {c} GROUP BY {cfk}) SELECT p.{pl}, g.s FROM g JOIN {p} p ON g.{cfk} = p.id WHERE g.s > (SELECT AVG(s) FROM g)")

        # Self-FK patterns (Cluster 5)
        if c and csfk:
            _emit(db, [
                f"Which {cn_n} do not report to anyone?",
                f"Find top-level {cn_n} whose {csfk} is missing or null",
                f"List {cn_n} with no upstream lead",
            ], f"SELECT {cl} FROM {c} WHERE {csfk} IS NULL")
            lead_names = [
                r[0] for r in conn.execute(
                    f"SELECT DISTINCT m.{cl} FROM {c} u JOIN {c} m ON u.{csfk} = m.id"
                ).fetchall()
            ]
            if lead_names:
                ln = str(lead_names[0]).replace("'", "''")
                _emit(db, [
                    f"Show {cn_n} reporting directly to {ln}",
                    f"Find direct reports under {ln}",
                ], f"SELECT u.{cl} FROM {c} u JOIN {c} m ON u.{csfk} = m.id WHERE m.{cl} = '{ln}'")
                _emit(db, [
                    f"List each {cs} along with their upstream {cs}'s name",
                    f"Show every subordinate {cs} and their manager name from {c}",
                ], f"SELECT u.{cl}, m.{cl} FROM {c} u JOIN {c} m ON u.{csfk} = m.id")
            if ccfk := sp.get("c_fk"):
                _emit(db, [
                    f"Find distinct pairs of {cs} names in the same {ccfk} where first id < second id",
                    f"List unique pairs of {cn_n} sharing the same {ccfk} with a.id < b.id",
                ], f"SELECT a.{cl}, b.{cl} FROM {c} a JOIN {c} b ON a.{ccfk} = b.{ccfk} AND a.id < b.id")
            if cl and c == "curators" or c == "team_members" or c == "subscribers" or c == "cashiers":
                _emit(db, [
                    f"Extract only the first name of each {cs}",
                    f"Show the first word of every {cs}'s name",
                ], f"SELECT SUBSTR({cl}, 1, INSTR({cl}, ' ') - 1) FROM {c} WHERE INSTR({cl}, ' ') > 0")

        # Fact table patterns: global running total (no PARTITION BY), LAG/LEAD, monthly strftime, conditional SUM(CASE WHEN), SUM(qty)
        _emit(db, [
            f"Compute a global running total of {fnum} ordered chronologically by {fdt}",
            f"Show each {fdt}, {fnum}, and overall cumulative sum of {fnum} ordered by date",
        ], f"SELECT {fdt}, {fnum}, SUM({fnum}) OVER (ORDER BY {fdt} ASC, id ASC) FROM {f} ORDER BY {fdt} ASC, id ASC")
        _emit(db, [
            f"Show each {fs}'s {fnum} alongside the previous {fnum} ordered by {fdt} using LAG()",
            f"List {fdt}, {fnum}, and preceding {fnum} via LAG ordered chronologically",
        ], f"SELECT id, {fdt}, {fnum}, LAG({fnum}) OVER (ORDER BY {fdt} ASC, id ASC) FROM {f} ORDER BY {fdt} ASC, id ASC")
        _emit(db, [
            f"Display {fdt}, {fnum}, and next {fnum} via LEAD ordered by {fdt}",
        ], f"SELECT id, {fdt}, {fnum}, LEAD({fnum}) OVER (ORDER BY {fdt} ASC, id ASC) FROM {f} ORDER BY {fdt} ASC, id ASC")
        _emit(db, [
            f"Summarize total {fnum} by month across {fn}",
            f"Show monthly {fnum} totals formatted as YYYY-MM",
        ], f"SELECT strftime('%Y-%m', {fdt}) AS m, SUM({fnum}) FROM {f} GROUP BY m ORDER BY m ASC")
        _emit(db, [
            f"How many total {fqty} were recorded across all {fn}?",
            f"What is the total sum of {fqty} across {f}?",
        ], f"SELECT SUM({fqty}) FROM {f}")
        _emit(db, [
            f"Find {fn} recorded in 2024 or later",
            f"List {fn} occurring during or after 2024",
        ], f"SELECT id, {fdt} FROM {f} WHERE {fdt} >= '2024-01-01'")
        _emit(db, [
            f"Find {fn} occurring in 2023 or earlier",
            f"List {fn} on or before end of 2023",
        ], f"SELECT id, {fdt} FROM {f} WHERE {fdt} <= '2023-12-31'")
        if fflag:
            _emit(db, [
                f"Calculate the percentage of {fn} where {fflag} = 1",
                f"What percent of {fn} have {fflag} equal to 1 rounded to 2 decimals?",
            ], f"SELECT ROUND(100.0 * SUM(CASE WHEN {fflag} = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) FROM {f}")
            _emit(db, [
                f"Count flagged vs unflagged ({fflag} = 1 vs 0) {fn}",
                f"Compare how many {fn} have {fflag} = 1 versus {fflag} = 0",
            ], f"SELECT SUM(CASE WHEN {fflag} = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN {fflag} = 0 THEN 1 ELSE 0 END) FROM {f}")
            # Universal zero-flag check on parent/fact
            if ffk == sp.get("c_fk") or ffk in ("ws_id", "outlet_id"):
                _emit(db, [
                    f"Which {pn} had zero flagged {fn} ({fflag} = 1) among their logged {fn}?",
                    f"Find {pn} whose {fn} never had {fflag} = 1",
                ], f"SELECT p.{pl} FROM {p} p JOIN {f} f ON p.id = f.{ffk} GROUP BY p.id, p.{pl} HAVING MAX(f.{fflag}) = 0")

        # Domain-specific Relational Division & Multi-CTE & Set Ops (Clusters 1, 2, 5)
        if db == "hotel_stays":
            _emit(db, [
                "Find guests who stayed at every property located in Seattle",
                "Which guests booked stays at all Seattle properties?",
            ], "SELECT g.guest_name FROM guests g JOIN stays s ON g.id = s.guest_id JOIN properties p ON s.property_id = p.id WHERE p.city = 'Seattle' GROUP BY g.id, g.guest_name HAVING COUNT(DISTINCT p.id) = (SELECT COUNT(*) FROM properties WHERE city = 'Seattle')")
            _emit(db, [
                "List properties located in Seattle OR Aspen",
                "Find hotels in Seattle or Aspen",
            ], "SELECT hotel_name FROM properties WHERE city IN ('Seattle', 'Aspen')")
        elif db == "saas_billing":
            _emit(db, [
                "Find workspaces that have both team members and at least one invoice",
                "Which workspaces appear in both team_members and invoices?",
            ], "SELECT w.ws_name FROM workspaces w JOIN team_members tm ON w.id = tm.ws_id INTERSECT SELECT w.ws_name FROM workspaces w JOIN invoices i ON w.id = i.ws_id")
            _emit(db, [
                "Find workspaces that have team members but no invoices",
                "Which workspaces have employees logged yet zero invoices?",
            ], "SELECT w.ws_name FROM workspaces w JOIN team_members tm ON w.id = tm.ws_id EXCEPT SELECT w.ws_name FROM workspaces w JOIN invoices i ON w.id = i.ws_id")
            _emit(db, [
                "Compute team member count and paid invoice total per workspace using two CTEs",
                "Using multi-CTE counts and sums, list workspace name, member count, and total amount_usd",
            ], "WITH m_cnt AS (SELECT ws_id, COUNT(*) AS mc FROM team_members GROUP BY ws_id), i_tot AS (SELECT ws_id, SUM(amount_usd) AS amt FROM invoices GROUP BY ws_id) SELECT w.ws_name, m_cnt.mc, i_tot.amt FROM workspaces w JOIN m_cnt ON w.id = m_cnt.ws_id JOIN i_tot ON w.id = i_tot.ws_id")
        elif db == "energy_grid":
            _emit(db, [
                "List power lines with both origin substation name and destination substation name",
                "Show each power line_code alongside from-substation and to-substation station names",
            ], "SELECT pl.line_code, s_from.station_name, s_to.station_name FROM power_lines pl JOIN substations s_from ON pl.from_substation_id = s_from.id JOIN substations s_to ON pl.to_substation_id = s_to.id")
            _emit(db, [
                "Show power lines connecting Northwind Hydro Hub and Eastport Turbine Station in either direction",
                "Find power_lines between Northwind Hydro Hub and Eastport Turbine Station either way",
            ], "SELECT pl.line_code FROM power_lines pl JOIN substations s1 ON pl.from_substation_id = s1.id JOIN substations s2 ON pl.to_substation_id = s2.id WHERE (s1.station_name = 'Northwind Hydro Hub' AND s2.station_name = 'Eastport Turbine Station') OR (s1.station_name = 'Eastport Turbine Station' AND s2.station_name = 'Northwind Hydro Hub')")
            _emit(db, [
                "Find power lines whose origin substation capacity_mw exceeds its destination substation capacity_mw",
            ], "SELECT pl.line_code FROM power_lines pl JOIN substations s1 ON pl.from_substation_id = s1.id JOIN substations s2 ON pl.to_substation_id = s2.id WHERE s1.capacity_mw > s2.capacity_mw")
        elif db == "museum_archive":
            _emit(db, [
                "Compute artifact count and curator count per gallery using two CTEs",
                "Return galleries that have both at least one curator and one artifact with their counts",
            ], "WITH c_cnt AS (SELECT gallery_id, COUNT(*) AS cc FROM curators GROUP BY gallery_id), a_cnt AS (SELECT gallery_id, COUNT(*) AS ac FROM artifacts GROUP BY gallery_id) SELECT g.gallery_name, c_cnt.cc, a_cnt.ac FROM galleries g JOIN c_cnt ON g.id = c_cnt.gallery_id JOIN a_cnt ON g.id = a_cnt.gallery_id WHERE c_cnt.cc >= 1 AND a_cnt.ac >= 1")
            _emit(db, [
                "Find galleries that have curators but no exhibited artifacts",
                "List galleries present in curators EXCEPT those with artifacts in exhibitions",
            ], "SELECT g.gallery_name FROM galleries g JOIN curators c ON g.id = c.gallery_id EXCEPT SELECT g.gallery_name FROM galleries g JOIN artifacts a ON g.id = a.gallery_id JOIN exhibitions e ON a.id = e.artifact_id")
            _emit(db, [
                "List artifacts with insured_value_k of at least 500 thousand (500000 USD)",
                "Which artifacts are insured for 600k or more?",
            ], "SELECT title, insured_value_k FROM artifacts WHERE insured_value_k >= 500")
        elif db == "telecom_billing":
            _emit(db, [
                "Find subscribers who used every Business mobile plan",
                "Which subscribers logged usage on all mobile plans in the Business category?",
            ], "SELECT s.subscriber_name FROM subscribers s JOIN usage_logs u ON s.id = u.subscriber_id JOIN mobile_plans mp ON u.plan_id = mp.id WHERE mp.category = 'Business' GROUP BY s.id, s.subscriber_name HAVING COUNT(DISTINCT mp.id) = (SELECT COUNT(*) FROM mobile_plans WHERE category = 'Business')")
            _emit(db, [
                "Show subscribers who used Business plans in both Metro towers and Mountain zone",
                "Find subscribers appearing on Metro towers and also on Mountain towers",
            ], "SELECT s.subscriber_name FROM subscribers s JOIN usage_logs u ON s.id = u.subscriber_id JOIN cell_towers ct ON u.tower_id = ct.id WHERE ct.zone = 'Metro' INTERSECT SELECT s.subscriber_name FROM subscribers s JOIN usage_logs u ON s.id = u.subscriber_id JOIN cell_towers ct ON u.tower_id = ct.id WHERE ct.zone = 'Mountain'")
            _emit(db, [
                "Which cell towers have never logged any usage?",
            ], "SELECT tower_code FROM cell_towers WHERE id NOT IN (SELECT tower_id FROM usage_logs WHERE tower_id IS NOT NULL)")
        elif db == "retail_pos":
            _emit(db, [
                "Find outlets that sold every Lighting or Kitchen SKU costing over 25",
                "Which outlets processed non-refunded sales across multiple SKUs?",
            ], "SELECT o.outlet_name FROM outlets o JOIN pos_receipts r ON o.id = r.outlet_id WHERE r.is_refunded = 0 GROUP BY o.id, o.outlet_name HAVING COUNT(DISTINCT r.sku_id) >= 2")
            _emit(db, [
                "Compute net revenue and refund count per outlet using CTEs",
                "Using CTEs for sales and cashiers, return outlet names with both cashiers and receipts",
            ], "WITH ch_cnt AS (SELECT outlet_id, COUNT(*) AS cc FROM cashiers GROUP BY outlet_id), rx_tot AS (SELECT outlet_id, SUM(net_paid) AS rev FROM pos_receipts GROUP BY outlet_id) SELECT o.outlet_name, ch_cnt.cc, rx_tot.rev FROM outlets o JOIN ch_cnt ON o.id = ch_cnt.outlet_id JOIN rx_tot ON o.id = rx_tot.outlet_id")
            _emit(db, [
                "Which SKUs have never appeared on any POS receipt?",
            ], "SELECT item_label FROM skus WHERE id NOT IN (SELECT sku_id FROM pos_receipts WHERE sku_id IS NOT NULL)")

        # --- Parametric multi-threshold, group-filter, and range-diff combinator across each domain ---
        if pg:
            gvals = _pick_live_thresholds(conn, p, pg)
            for gv in gvals:
                gvs = str(gv).replace("'", "''")
                _emit(db, [
                    f"List all {pn} in {gv}",
                    f"Show every {ps} whose {pg} is {gv}",
                    f"Which {pn} belong to {pg} {gv}?",
                ], f"SELECT {pl} FROM {p} WHERE {pg} = '{gvs}'")
                _emit(db, [
                    f"Exclude {pn} in {gv}",
                    f"List {pn} whose {pg} is not {gv}",
                ], f"SELECT {pl} FROM {p} WHERE {pg} != '{gvs}'")
                if pnum and pvals:
                    mid = pvals[len(pvals) // 2]
                    _emit(db, [
                        f"Show {pn} in {gv} with {pnum} at least {mid}",
                        f"Find {pn} where {pg} = '{gvs}' and {pnum} >= {mid}",
                    ], f"SELECT {pl}, {pnum} FROM {p} WHERE {pg} = '{gvs}' AND {pnum} >= {mid}")
                    _emit(db, [
                        f"What is the total {pnum} for {pn} in {gv}?",
                        f"Calculate sum of {pnum} where {pg} is '{gvs}'",
                    ], f"SELECT SUM({pnum}) FROM {p} WHERE {pg} = '{gvs}'")
                    _emit(db, [
                        f"What is the highest {pnum} minus lowest {pnum} for {gv}?",
                        f"Find the difference between max and min {pnum} in {gv}",
                    ], f"SELECT MAX({pnum}) - MIN({pnum}) FROM {p} WHERE {pg} = '{gvs}'")
            if len(gvals) >= 2:
                g1, g2 = str(gvals[0]).replace("'", "''"), str(gvals[1]).replace("'", "''")
                _emit(db, [
                    f"List {pn} in {gvals[0]} or {gvals[1]}",
                    f"Show {pn} whose {pg} is either {gvals[0]} or {gvals[1]}",
                ], f"SELECT {pl} FROM {p} WHERE {pg} IN ('{g1}', '{g2}')")
                _emit(db, [
                    f"Count how many {pn} belong to each {pg}",
                    f"Show the number of {pn} per {pg}",
                ], f"SELECT {pg}, COUNT(*) FROM {p} GROUP BY {pg}")
                if pnum:
                    _emit(db, [
                        f"Find the difference between highest and lowest {pnum} for each {pg}",
                        f"Compute MAX({pnum}) - MIN({pnum}) per {pg}",
                    ], f"SELECT {pg}, MAX({pnum}) - MIN({pnum}) FROM {p} GROUP BY {pg}")
                    _emit(db, [
                        f"Order {pg} groups from largest total {pnum} to smallest",
                        f"Rank each {pg} by combined {pnum} descending",
                    ], f"SELECT {pg}, SUM({pnum}) FROM {p} GROUP BY {pg} ORDER BY SUM({pnum}) DESC")
        if c and cfk:
            if cnum:
                cvals = _pick_live_thresholds(conn, c, cnum)
                for th_i in ({0, len(cvals) // 2} if cvals else ()):
                    tv = cvals[th_i]
                    _emit(db, [
                        f"Show {cn_n} together with their {ps} name where {cnum} >= {tv}",
                        f"List {c}.{cl}, {p}.{pl}, and {cnum} for {cn_n} having {cnum} at least {tv}",
                    ], f"SELECT c.{cl}, p.{pl}, c.{cnum} FROM {c} c JOIN {p} p ON c.{cfk} = p.id WHERE c.{cnum} >= {tv}")
                # 2-hop fact -> child -> parent joins when fact links through child
                if ffk == sp.get("c_fk") or sp["db"] in ("fleet_ops", "factory_qc"):
                    _emit(db, [
                        f"Show each {ps} and total {fnum} across all its {cn_n} and {fn} including zero",
                        f"Compute {p}.{pl} and COALESCE(SUM({f}.{fnum}), 0) across {c} and {f}",
                    ], f"SELECT p.{pl}, COALESCE(SUM(f.{fnum}), 0) FROM {p} p LEFT JOIN {c} c ON p.id = c.{cfk} LEFT JOIN {f} f ON c.id = f.{ffk} GROUP BY p.id, p.{pl}")
                    _emit(db, [
                        f"Which {ps} has the highest combined {fnum} across its {cn_n}?",
                        f"Find the top {ps} by summed {fnum} via {cn_n}",
                    ], f"SELECT p.{pl}, SUM(f.{fnum}) FROM {p} p JOIN {c} c ON p.id = c.{cfk} JOIN {f} f ON c.id = f.{ffk} GROUP BY p.id, p.{pl} ORDER BY SUM(f.{fnum}) DESC LIMIT 1")
            for lim_k in (1, 2, 3):
                _emit(db, [
                    f"Show the top {lim_k} {pn} with the most {cn_n}",
                    f"List top {lim_k} {pn} ordered by {cs} count descending",
                ], f"SELECT p.{pl}, COUNT(c.id) FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} ORDER BY COUNT(c.id) DESC LIMIT {lim_k}")
                if cnum:
                    _emit(db, [
                        f"Show the top {lim_k} {cn_n} by {cnum} per {ps} using ROW_NUMBER()",
                    ], f"SELECT {cfk}, {cl}, {cnum} FROM (SELECT {cfk}, {cl}, {cnum}, ROW_NUMBER() OVER (PARTITION BY {cfk} ORDER BY {cnum} DESC) AS rn FROM {c}) WHERE rn <= {lim_k}")
        fvals = _pick_live_thresholds(conn, f, fnum)
        if fvals:
            fmid = fvals[len(fvals) // 2]
            _emit(db, [
                f"List {fn} with {fnum} exceeding {fmid}",
                f"Show every {fs} where {fnum} > {fmid}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} WHERE {fnum} > {fmid}")
            _emit(db, [
                f"What is the total {fnum} of {fn} where {fnum} >= {fmid}?",
            ], f"SELECT SUM({fnum}) FROM {f} WHERE {fnum} >= {fmid}")
            _emit(db, [
                f"Find the earliest 2 {fn} chronologically",
                f"List the 2 oldest {fn} by {fdt}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} ORDER BY {fdt} ASC, id ASC LIMIT 2")
            _emit(db, [
                f"Find the latest 2 {fn} chronologically",
                f"List the 2 most recent {fn} by {fdt}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} ORDER BY {fdt} DESC, id DESC LIMIT 2")
            _emit(db, [
                f"Compute running average of {fnum} ordered chronologically by {fdt}",
                f"Show cumulative total of {fnum} over all {fn} ordered by {fdt} ascending",
                f"For each {fs} ordered by {fdt}, display {fnum} and running sum without partitioning",
            ], f"SELECT id, {fdt}, {fnum}, SUM({fnum}) OVER (ORDER BY {fdt} ASC, id ASC) FROM {f} ORDER BY {fdt} ASC, id ASC")
            _emit(db, [
                f"Find {fn} whose {fnum} exceeds the overall average {fnum}",
                f"Which {fn} have {fnum} strictly greater than mean {fnum}?",
                f"Show every {fs} costing or scoring above average {fnum}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} WHERE {fnum} > (SELECT AVG({fnum}) FROM {f})")
            _emit(db, [
                f"Find {fn} with {fnum} below overall average {fnum}",
                f"Show {fn} where {fnum} is less than average {fnum}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} WHERE {fnum} < (SELECT AVG({fnum}) FROM {f})")
            _emit(db, [
                f"What is the total {fqty} across all {fn} combined?",
                f"Calculate grand total {fqty} over every {fs}",
                f"Find SUM({fqty}) across {f} without grouping",
            ], f"SELECT SUM({fqty}) FROM {f}")
            for fv_idx in (0, len(fvals) // 2):
                fv_th = fvals[fv_idx]
                _emit(db, [
                    f"Using a CTE, filter {fn} with {fnum} >= {fv_th} then count them",
                    f"Compute a CTE of {fn} having {fnum} at least {fv_th} and return total count",
                ], f"WITH f_sub AS (SELECT id, {fnum} FROM {f} WHERE {fnum} >= {fv_th}) SELECT COUNT(*) FROM f_sub")

        c2, c2l, c2grp, c2num = sp.get("child2"), sp.get("c2_lbl"), sp.get("c2_grp"), sp.get("c2_num")
        if c2 and c2l and c2num:
            c2n, c2s = sp.get("c2_noun", c2), sp.get("c2_sing", c2)
            _emit(db, [
                f"Rank {c2n} by {c2num} from highest to lowest along with their {c2num}",
                f"List all {c2n} sorted by {c2num} from largest to smallest",
                f"Order {c2n} descending by {c2num}",
            ], f"SELECT {c2l}, {c2num} FROM {c2} ORDER BY {c2num} DESC")
            _emit(db, [
                f"What is the combined {c2num} of every {c2s}?",
                f"Calculate the total {c2num} across all {c2n} in {db}",
            ], f"SELECT SUM({c2num}) FROM {c2}")
            _emit(db, [
                f"Which {c2s} has the longest {c2l}?",
                f"Find the {c2s} whose {c2l} is longest in character length",
            ], f"SELECT {c2l} FROM {c2} ORDER BY LENGTH({c2l}) DESC LIMIT 1")
            _emit(db, [
                f"Which {c2n} have a {c2l} containing more than two words?",
                f"Find {c2n} with strictly over 2 words in {c2l}",
            ], f"SELECT {c2l} FROM {c2} WHERE LENGTH({c2l}) - LENGTH(REPLACE({c2l}, ' ', '')) + 1 > 2")
            if c2grp:
                _emit(db, [
                    f"Find {c2n} whose {c2num} exceeds the average {c2num} of their own {c2grp}",
                    f"Which {c2n} have higher {c2num} than the mean for their {c2grp}?",
                ], f"SELECT x1.{c2l}, x1.{c2num} FROM {c2} x1 WHERE x1.{c2num} > (SELECT AVG(x2.{c2num}) FROM {c2} x2 WHERE x2.{c2grp} = x1.{c2grp})")
                _emit(db, [
                    f"Find the single highest-{c2num} {c2s} within each {c2grp}",
                    f"Within each {c2grp}, show top {c2s} ordered by {c2num} descending",
                ], f"SELECT {c2grp}, {c2l}, {c2num} FROM (SELECT {c2grp}, {c2l}, {c2num}, ROW_NUMBER() OVER (PARTITION BY {c2grp} ORDER BY {c2num} DESC) AS rn FROM {c2}) WHERE rn = 1")
                _emit(db, [
                    f"Show each {c2grp}'s percentage share of total {c2num}",
                    f"Compute percent share of {c2num} per {c2grp} using window sums",
                ], f"SELECT {c2grp}, ROUND(100.0 * SUM({c2num}) / SUM(SUM({c2num})) OVER (), 2) FROM {c2} GROUP BY {c2grp}")
                _emit(db, [
                    f"Find the difference between highest and lowest {c2num} for each {c2grp}",
                ], f"SELECT {c2grp}, MAX({c2num}) - MIN({c2num}) FROM {c2} GROUP BY {c2grp}")

        # Additional multi-paraphrase coverage on MIN/MAX, DISTINCT, HAVING sums/averages, child groups & years
        if pnum and pvals:
            _emit(db, [
                f"What is the maximum {pnum} among all {pn}?",
                f"Find the highest {pnum} across {p}",
            ], f"SELECT MAX({pnum}) FROM {p}")
            _emit(db, [
                f"What is the minimum {pnum} among all {pn}?",
                f"Find the lowest {pnum} across {p}",
            ], f"SELECT MIN({pnum}) FROM {p}")
            if len(pvals) >= 3:
                lo_v, hi_v = pvals[1], pvals[-1]
                _emit(db, [
                    f"List {pn} with {pnum} between {lo_v} and {hi_v}",
                    f"Show every {ps} whose {pnum} is from {lo_v} to {hi_v}",
                ], f"SELECT {pl}, {pnum} FROM {p} WHERE {pnum} BETWEEN {lo_v} AND {hi_v}")
        if pg:
            _emit(db, [
                f"List all distinct {pg} values among {pn}",
                f"What unique {pg} categories exist in {p}?",
            ], f"SELECT DISTINCT {pg} FROM {p}")
        if c and cnum:
            _emit(db, [
                f"What is the highest, lowest, and average {cnum} across all {cn_n}?",
                f"Summarize MAX, MIN, and AVG of {cnum} for {cn_n}",
            ], f"SELECT MAX({cnum}), MIN({cnum}), AVG({cnum}) FROM {c}")
            _emit(db, [
                f"Sort all {cn_n} from highest {cnum} to lowest along with their {cnum}",
                f"Rank {cn_n} by {cnum} from largest to smallest",
            ], f"SELECT {cl}, {cnum} FROM {c} ORDER BY {cnum} DESC")
            _emit(db, [
                f"Which {cs} has the smallest {cnum}?",
                f"Find the {cs} with the lowest {cnum}",
            ], f"SELECT {cl}, {cnum} FROM {c} ORDER BY {cnum} ASC LIMIT 1")
            _emit(db, [
                f"Which {cs} has the largest {cnum}?",
                f"Find the {cs} with the highest {cnum}",
            ], f"SELECT {cl}, {cnum} FROM {c} ORDER BY {cnum} DESC LIMIT 1")
            if cfk:
                c_sums = [r[0] for r in conn.execute(f"SELECT SUM({cnum}) FROM {c} GROUP BY {cfk} ORDER BY 1").fetchall() if r[0] is not None]
                if c_sums:
                    c_sum_mid = round(float(c_sums[len(c_sums) // 2]), 2)
                    _emit(db, [
                        f"Which {pn} have total {cnum} at least {c_sum_mid} across their {cn_n}?",
                        f"List {pn} whose summed {cs} {cnum} is {c_sum_mid} or more",
                    ], f"SELECT p.{pl}, SUM(c.{cnum}) FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING SUM(c.{cnum}) >= {c_sum_mid}")
                c_avgs = [r[0] for r in conn.execute(f"SELECT AVG({cnum}) FROM {c} GROUP BY {cfk} ORDER BY 1").fetchall() if r[0] is not None]
                if c_avgs:
                    c_avg_mid = round(float(c_avgs[0]), 2)
                    _emit(db, [
                        f"List {pn} with average {cs} {cnum} >= {c_avg_mid}",
                        f"Find {pn} whose {cn_n} average at least {c_avg_mid} in {cnum}",
                    ], f"SELECT p.{pl}, AVG(c.{cnum}) FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING AVG(c.{cnum}) >= {c_avg_mid}")
                    _emit(db, [
                        f"Find {pn} where every single {cs} has {cnum} >= {c_avg_mid} using HAVING MIN",
                        f"Which {pn} have all of their {cn_n} at or above {c_avg_mid} {cnum}?",
                    ], f"SELECT p.{pl} FROM {p} p JOIN {c} c ON p.id = c.{cfk} GROUP BY p.id, p.{pl} HAVING MIN(c.{cnum}) >= {c_avg_mid}")
        if c and cgrp:
            cg_vals = _pick_live_thresholds(conn, c, cgrp)
            for cgv in cg_vals:
                cgvs = str(cgv).replace("'", "''")
                _emit(db, [
                    f"Show every {cs} with {cgrp} {cgv}",
                    f"List {cn_n} whose {cgrp} equals {cgv}",
                ], f"SELECT {cl} FROM {c} WHERE {cgrp} = '{cgvs}'")
            _emit(db, [
                f"Count how many {cn_n} belong to each {cgrp}",
                f"Show {cs} counts grouped by {cgrp}",
            ], f"SELECT {cgrp}, COUNT(*) FROM {c} GROUP BY {cgrp}")
            if cnum:
                _emit(db, [
                    f"Find {cn_n} earning or priced above the average {cnum} for their own {cgrp}",
                    f"Show {cn_n} whose {cnum} beats their {cgrp} mean {cnum}",
                ], f"SELECT c1.{cl}, c1.{cnum} FROM {c} c1 WHERE c1.{cnum} > (SELECT AVG(c2.{cnum}) FROM {c} c2 WHERE c2.{cgrp} = c1.{cgrp})")
        cyr = sp.get("c_year")
        if c and cyr:
            cy_vals = _pick_live_thresholds(conn, c, cyr)
            if cy_vals:
                cy_mid = cy_vals[len(cy_vals) // 2]
                _emit(db, [
                    f"List {cn_n} with {cyr} in or after {cy_mid}",
                    f"Show {cn_n} from {cy_mid} or later",
                ], f"SELECT {cl}, {cyr} FROM {c} WHERE {cyr} >= {cy_mid}")
                _emit(db, [
                    f"List {cn_n} with {cyr} in {cy_mid} or earlier",
                    f"Show {cn_n} on or before {cy_mid}",
                ], f"SELECT {cl}, {cyr} FROM {c} WHERE {cyr} <= {cy_mid}")
        if fvals:
            f_lo, f_hi = fvals[0], fvals[-1]
            _emit(db, [
                f"Find total {fnum}, average {fnum}, and count across all {fn}",
            ], f"SELECT SUM({fnum}), AVG({fnum}), COUNT(*) FROM {f}")
            _emit(db, [
                f"List {fn} with {fnum} between {f_lo} and {f_hi}",
            ], f"SELECT id, {fdt}, {fnum} FROM {f} WHERE {fnum} BETWEEN {f_lo} AND {f_hi}")
            _emit(db, [
                f"Count distinct {fdt} dates recorded in {f}",
                f"How many unique dates appear in {f}?",
            ], f"SELECT COUNT(DISTINCT {fdt}) FROM {f}")

    # Deduplicate by (db, q.lower()) while keeping diverse high-value coverage up to target_count
    seen = set()
    unique: List[Tuple[str, str, str]] = []
    for db, q, sql in raw_pairs:
        key = (db, q.strip().lower())
        if key not in seen:
            seen.add(key)
            unique.append((db, q, sql))
    if len(unique) > target_count:
        rng = random.Random(42)
        rng.shuffle(unique)
        unique = unique[:target_count]
    return unique


def _create_disjoint_conn(db_key: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    schema_d = DISJOINT_SCHEMAS[db_key]
    for tbl, info in schema_d["tables"].items():
        col_defs = ", ".join(f"{cn} {ct}" for cn, ct in info["columns"])
        conn.execute(f"CREATE TABLE {tbl} ({col_defs})")
    for tbl, rows_t in DISJOINT_SEED_DATA.get(db_key, {}).items():
        if rows_t:
            placeholders = ", ".join("?" for _ in rows_t[0])
            conn.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", rows_t)
    conn.commit()
    return conn


def _validate_sqlite_sql(sql_text: str) -> Optional[str]:
    """Validates and normalizes `sql_text` for SQLite compatibility via sqlglot."""
    cleaned = (sql_text or "").strip().rstrip(";")
    if not cleaned or _NON_SQLITE_RE.search(cleaned):
        return None
    try:
        parsed = sqlglot.parse_one(cleaned, read="sqlite")
        if parsed is None:
            return None
        return cleaned
    except Exception:
        return None


def _is_hard_spider_sql(sql_text: str) -> bool:
    """Keeps only non-trivial multi-table/nested Spider queries for the 10% Spider cap."""
    s_up = (sql_text or "").upper()
    sub_cnt = len(re.findall(r"\bSELECT\b", s_up))
    has_join = " JOIN " in s_up
    has_having = " HAVING " in s_up
    has_set = bool(re.search(r"\b(?:INTERSECT|EXCEPT|UNION)\b", s_up))
    has_adv = bool(re.search(r"\b(?:CASE\s+WHEN|OVER\s*\(|WITH\s+)", s_up))
    return has_join or has_having or has_set or has_adv or sub_cnt >= 2


def _format_schema_prompt(
    schema_dict: Dict[str, Any],
    db_key: Optional[str] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
) -> str:
    """Formats range/value-annotated compact schema identical to `qwen_helper._build_compact_schema_context`."""
    sc = schema_dict
    if db_key and not sc.get("db_name"):
        sc = {**schema_dict, "db_name": db_key}
    compact = _build_compact_schema_context(sc, eg_conn=eg_conn)
    notes = DISJOINT_GLOSSARY.get((db_key or sc.get("db_name") or "").lower(), [])
    if notes and "Glossary:" not in compact:
        compact = compact.rstrip() + "\nGlossary:\n" + "\n".join(f"- {n}" for n in notes)
    return compact


def _make_chatml_record(
    question: str,
    schema_dict: Dict[str, Any],
    sql: str,
    source: str,
    db_key: Optional[str] = None,
    eg_conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    schema_block = _format_schema_prompt(schema_dict, db_key=db_key, eg_conn=eg_conn)
    hint = ""
    if eg_conn is not None:
        col_stats = compute_col_stats(schema_dict, eg_conn=eg_conn)
        scale_h = build_scale_hints(question, col_stats)
        if scale_h:
            hint = "\n" + "\n".join(scale_h)
    user_msg = f"{schema_block}{hint}\n\nQuestion:\n{question.strip()}"
    ans_sql = sql.strip()
    return {
        "source": source,
        "db_key": db_key or schema_dict.get("db_name") or "",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": ans_sql},
        ],
    }


def _dict_to_sqlite_schema(meta_str: str) -> Optional[Dict[str, Any]]:
    """Converts merged_data schema metadata dict string into internal `schema_dict` format."""
    try:
        meta = ast.literal_eval(meta_str)
        if isinstance(meta, dict) and "table" in meta and "columns" in meta:
            t_name = str(meta["table"]).strip()
            cols = [(str(c).strip(), "VARCHAR(100)") for c in meta["columns"] if str(c).strip()]
            if t_name and cols:
                return {"db_name": "merged", "tables": {t_name: {"columns": cols}}, "foreign_keys": {}}
    except Exception:
        pass
    return None


def _ddl_text_to_schema_dict(
    ddl_text: str,
    db_name: str = "sqlite_db",
    fallback_sql: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Parses CREATE TABLE statements (columns + FOREIGN KEY edges) via sqlglot into internal `schema_dict`."""
    tables: Dict[str, Any] = {}
    fks: Dict[str, List[Tuple[str, str, str]]] = {}
    if ddl_text:
        try:
            stmts = sqlglot.parse(ddl_text, read="sqlite")
            for st in stmts:
                if not isinstance(st, exp.Create):
                    continue
                tbl_node = st.find(exp.Table)
                if not tbl_node or not tbl_node.name:
                    continue
                t_name = tbl_node.name
                cols: List[Tuple[str, str]] = []
                for cdef in st.find_all(exp.ColumnDef):
                    cname = cdef.name
                    ctype = cdef.args.get("kind")
                    ctype_s = ctype.sql(dialect="sqlite") if ctype is not None else "TEXT"
                    if cname:
                        cols.append((cname, ctype_s))
                        ref_node = cdef.find(exp.Reference)
                        if ref_node:
                            r_tbl = ref_node.find(exp.Table)
                            r_cols = [c.name for c in ref_node.find_all(exp.Identifier) if c.name]
                            if r_tbl and r_tbl.name:
                                p_col = r_cols[-1] if r_cols else "id"
                                fks.setdefault(t_name, []).append((r_tbl.name, cname, p_col))
                for fk_nd in st.find_all(exp.ForeignKey):
                    src_cols = [idn.name for idn in (fk_nd.expressions or []) if getattr(idn, "name", None)]
                    ref_nd = fk_nd.args.get("reference")
                    if ref_nd:
                        r_tbl = ref_nd.find(exp.Table)
                        r_schema = ref_nd.this
                        p_cols = [c.name for c in (r_schema.expressions if isinstance(r_schema, exp.Schema) else []) if getattr(c, "name", None)]
                        if r_tbl and r_tbl.name and src_cols:
                            fks.setdefault(t_name, []).append((r_tbl.name, src_cols[0], p_cols[0] if p_cols else "id"))
                if cols:
                    tables[t_name] = {"columns": cols}
        except Exception:
            tables = {}
    if fallback_sql:
        try:
            parsed_sql = sqlglot.parse_one(fallback_sql, read="sqlite")
            inferred = extract_multi_table_schema_from_sql(parsed_sql, db_id=db_name)
            if not tables and inferred:
                return inferred
            if tables and inferred:
                tbl_lower_map = {t.lower(): t for t in tables}
                for src_t, edges in (inferred.get("foreign_keys") or {}).items():
                    real_src = tbl_lower_map.get(src_t.lower(), src_t)
                    for pt, fc, pc in edges:
                        real_pt = tbl_lower_map.get(pt.lower(), pt)
                        edge = (real_pt, fc, pc)
                        if real_src in tables and real_pt in tables and edge not in fks.get(real_src, ()):
                            fks.setdefault(real_src, []).append(edge)
        except Exception:
            pass
    return {"db_name": db_name, "tables": tables, "foreign_keys": fks} if tables else None


DEFAULT_DPO_OUT = os.path.join(BASE_DIR, "checkpoints", "qwen_dpo_adapter")


def _mutate_sql_for_dpo(sql: str, question: str, db_key: str) -> List[str]:
    """Produces realistic SQLite anti-pattern corruptions to mine execution-grounded DPO negatives."""
    negatives: List[str] = []
    q = (question or "").lower()
    s = (sql or "").strip()
    su = s.upper()

    # 1. Strip WHERE fk IS NOT NULL inside NOT IN (...)
    if "NOT IN" in su and "IS NOT NULL" in su:
        negatives.append(re.sub(r"\s+(?:WHERE|AND)\s+[a-zA-Z0-9_.]+\s+IS\s+NOT\s+NULL", "", s, flags=re.I))
    # 2. Hallucinated <db_key>.<table> prefix
    if "." not in s.split("FROM", 1)[-1].split("WHERE", 1)[0]:
        pass
    m_tbl = re.search(r"\bFROM\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", s, flags=re.I)
    if m_tbl and db_key:
        tn = m_tbl.group(1)
        negatives.append(re.sub(rf"\bFROM\s+{re.escape(tn)}\b", f"FROM {db_key}.{tn}", s, count=1, flags=re.I))
    # 3. Scalar total corrupted with unnecessary GROUP BY label
    if re.search(r"\b(?:combined|total|grand\s+total)\b", q) and "GROUP BY" not in su and "OVER" not in su:
        m_sum = re.match(r"^\s*SELECT\s+(SUM\([^)]+\))\s+FROM\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*$", s, flags=re.I)
        if m_sum:
            negatives.append(f"SELECT id, {m_sum.group(1)} FROM {m_sum.group(2)} GROUP BY id")
    # 4. Global LIMIT 1 instead of ROW_NUMBER() OVER (PARTITION BY ...)
    if "ROW_NUMBER()" in su and "PARTITION BY" in su:
        m_rn = re.search(r"SELECT\s+([^,]+),\s*([^,]+),\s*([^,\s]+)\s+FROM\s*\(\s*SELECT.+?ORDER\s+BY\s+([^\s]+)\s+(DESC|ASC).+?\bFROM\s+([a-zA-Z_]+)", s, flags=re.I | re.S)
        if m_rn:
            negatives.append(f"SELECT {m_rn.group(2)}, {m_rn.group(3)} FROM {m_rn.group(6)} ORDER BY {m_rn.group(4)} {m_rn.group(5)} LIMIT 1")
    # 5. Reverse ORDER BY ASC <-> DESC
    if re.search(r"\bORDER\s+BY\b.+?\bDESC\b", s, flags=re.I | re.S):
        negatives.append(re.sub(r"\bDESC\b", "ASC", s, count=1, flags=re.I))
    elif re.search(r"\bORDER\s+BY\b.+?\bASC\b", s, flags=re.I | re.S):
        negatives.append(re.sub(r"\bASC\b", "DESC", s, count=1, flags=re.I))
    # 6. CASE WHEN classification split with UNION
    if "CASE WHEN" in su and "UNION" not in su:
        m_cw = re.match(r"^\s*SELECT\s+([a-zA-Z_.]+),\s*CASE\s+WHEN\s+([^\s]+\s*(?:>=|>|<=|<|=)\s*[^\s]+)\s+THEN\s+'([^']+)'\s+ELSE\s+'([^']+)'\s+END\s+FROM\s+([a-zA-Z_]+)", s, flags=re.I)
        if m_cw:
            negatives.append(f"SELECT {m_cw.group(1)}, '{m_cw.group(3)}' FROM {m_cw.group(5)} WHERE {m_cw.group(2)} UNION SELECT {m_cw.group(1)}, '{m_cw.group(4)}' FROM {m_cw.group(5)}")
    # 7. LEFT JOIN COUNT(child.id) replaced by INNER JOIN or COUNT(*)
    if "LEFT JOIN" in su and "COUNT(" in su:
        negatives.append(re.sub(r"\bCOUNT\s*\([^)]+\)", "COUNT(*)", s, flags=re.I))
        negatives.append(re.sub(r"\bLEFT\s+JOIN\b", "INNER JOIN", s, flags=re.I))
    # 8. SUM <-> AVG swap
    if "SUM(" in su and "OVER" not in su and "CASE WHEN" not in su:
        negatives.append(re.sub(r"\bSUM\s*\(", "AVG(", s, count=1, flags=re.I))
    # 9. Correlated alias bug (p2.grp = p2.grp instead of p2.grp = p1.grp)
    if re.search(r"\bWHERE\s+[a-z]\d\.[a-z_]+\s*=\s*[a-z]\d\.[a-z_]+\b", s, flags=re.I):
        negatives.append(re.sub(r"(\bWHERE\s+)([a-z])2(\.[a-z_]+\s*=\s*)[a-z]1(\.[a-z_]+)", r"\g<1>\g<2>2\g<3>\g<2>2\g<4>", s, flags=re.I))
    # 10. Global running total polluted by PARTITION BY or GROUP BY window SUM(col) OVER () instead of SUM(SUM(col)) OVER ()
    if "SUM(SUM(" in su and "OVER" in su:
        negatives.append(re.sub(r"SUM\s*\(\s*SUM\s*\(([^)]+)\)\s*\)", r"SUM(\1)", s, flags=re.I))
    # 11. Universal quantifier HAVING MIN/MAX replaced by WHERE filter
    if "HAVING MIN(" in su:
        negatives.append(re.sub(r"\s+GROUP\s+BY\s+.+?\bHAVING\s+MIN\s*\(([^)]+)\)\s*>=\s*(\S+)", r" WHERE \1 >= \2", s, flags=re.I))
    # 12. INTERSECT replaced by un-deduplicated INNER JOIN or SELECT *
    if "INTERSECT" in su:
        first_branch = s.split("INTERSECT", 1)[0].strip()
        negatives.append(first_branch)
    # 13. LIKE wildcard reversal
    m_lk = re.search(r"\bLIKE\s+'%([a-z0-9])%'", s, flags=re.I)
    if m_lk:
        negatives.append(re.sub(rf"\bLIKE\s+'%{re.escape(m_lk.group(1))}%'", f"LIKE '%{m_lk.group(1)}'", s, count=1, flags=re.I))

    return [n.strip() for n in negatives if n and n.strip().lower() != s.lower()]


def build_dpo_dataset(
    synthetic_triples: List[Tuple[str, str, str]],
    conns: Dict[str, sqlite3.Connection],
    output_dir: str,
    max_pairs: int = 1200,
    seed: int = 42,
) -> Tuple[str, int]:
    """Builds execution-grounded `(prompt, chosen, rejected)` preference triples verified against SQLite."""
    os.makedirs(output_dir, exist_ok=True)
    dpo_rows: List[Dict[str, Any]] = []
    seen = set()

    for db_key, q_txt, chosen_sql in synthetic_triples:
        if db_key not in conns:
            continue
        c_ok, _, c_rows, _ = execute_query(conns[db_key], chosen_sql, read_only=True)
        if not c_ok or not c_rows:
            continue
        c_norm = sorted(tuple(str(v) for v in r) for r in c_rows)
        schema_d = DISJOINT_SCHEMAS[db_key]
        candidates = _mutate_sql_for_dpo(chosen_sql, q_txt, db_key)
        for rej_sql in candidates:
            r_ok, _, r_rows, _ = execute_query(conns[db_key], rej_sql, read_only=True)
            is_distinct_failure = (not r_ok) or (sorted(tuple(str(v) for v in r) for r in (r_rows or [])) != c_norm)
            if not is_distinct_failure:
                continue
            k_pair = (q_txt.strip().lower(), rej_sql.strip().lower())
            if k_pair in seen:
                continue
            seen.add(k_pair)
            rec = _make_chatml_record(q_txt, schema_d, chosen_sql, "dpo_disjoint", db_key=db_key, eg_conn=conns[db_key])
            dpo_rows.append({
                "db_key": db_key,
                "prompt": rec["messages"][:2],
                "chosen": [{"role": "assistant", "content": chosen_sql.strip()}],
                "rejected": [{"role": "assistant", "content": rej_sql.strip()}],
            })
            break

    rng = random.Random(seed)
    rng.shuffle(dpo_rows)
    if len(dpo_rows) > max_pairs:
        dpo_rows = dpo_rows[:max_pairs]

    dpo_path = os.path.join(output_dir, "dpo_train.jsonl")
    with open(dpo_path, "w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dpo_path, len(dpo_rows)


def build_qlora_dataset(
    output_dir: str = DEFAULT_DATA_OUT,
    use_hf: bool = False,
    bird_limit: int = 4000,
    open_sqlite_limit: int = 2000,
    synth_target: int = 2300,
    use_sqale: bool = False,
    sqale_limit: int = 2000,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> Tuple[str, str, Dict[str, int]]:
    """
    Builds de-biased 4-way ChatML JSONL train/val splits (~8,500-9,500 total) + execution-grounded `dpo_train.jsonl`:
      - `bird_sqlite` (~4,000 from BIRD-SQL + local SQLite corpus)
      - `open_sqlite` (~2,000 from Gretel/SQaLe)
      - `anti_failure` (~2,000-2,500 unique execution-verified pairs across 8 disjoint schemas)
      - `spider_hard` (<=10% cap, Hard/Extra Hard multi-table Spider queries only)
    Validation set is constructed exclusively from non-Spider records.
    """
    os.makedirs(output_dir, exist_ok=True)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "bird_sqlite": [],
        "open_sqlite": [],
        "anti_failure": [],
        "spider_hard": [],
    }
    seen_q_sql: set = set()
    stats: Dict[str, int] = {
        "bird_sqlite": 0,
        "open_sqlite": 0,
        "anti_failure": 0,
        "spider_hard": 0,
        "skipped_invalid": 0,
        "skipped_easy_spider": 0,
    }

    def _add_to_bucket(
        bucket: str,
        q: str,
        schema_d: Dict[str, Any],
        sql: str,
        db_key: Optional[str] = None,
        eg_conn: Optional[sqlite3.Connection] = None,
    ):
        key = (q.strip().lower(), sql.strip().lower())
        if key in seen_q_sql:
            return
        seen_q_sql.add(key)
        buckets[bucket].append(_make_chatml_record(q, schema_d, sql, bucket, db_key=db_key, eg_conn=eg_conn))
        stats[bucket] = stats.get(bucket, 0) + 1

    # 1. Execution-verified Disjoint Anti-Failure Synthetic Suite (0 overlap with eval DBs)
    disjoint_conns: Dict[str, sqlite3.Connection] = {}
    verified_synth_triples: List[Tuple[str, str, str]] = []
    try:
        for db_k in DISJOINT_SCHEMAS:
            disjoint_conns[db_k] = _create_disjoint_conn(db_k)
        gen_pairs = _generate_disjoint_synthetic_pairs(disjoint_conns, target_count=synth_target)
        for db_name, q_txt, sql_txt in list(ANTI_FAILURE_SEED_PAIRS) + gen_pairs:
            valid_sql = _validate_sqlite_sql(sql_txt)
            if not valid_sql or db_name not in disjoint_conns:
                stats["skipped_invalid"] += 1
                continue
            ok, _, _, _ = execute_query(disjoint_conns[db_name], valid_sql, read_only=True)
            if ok:
                verified_synth_triples.append((db_name, q_txt, valid_sql))
                _add_to_bucket(
                    "anti_failure",
                    q_txt,
                    DISJOINT_SCHEMAS[db_name],
                    valid_sql,
                    db_key=db_name,
                    eg_conn=disjoint_conns[db_name],
                )
            else:
                stats["skipped_invalid"] += 1
        dpo_path, dpo_cnt = build_dpo_dataset(verified_synth_triples, disjoint_conns, output_dir, seed=seed)
        stats["dpo_pairs"] = dpo_cnt
        sandbox_path = os.path.join(output_dir, "disjoint_sandboxes.json")
        with open(sandbox_path, "w", encoding="utf-8") as sbf:
            json.dump({"schemas": DISJOINT_SCHEMAS, "seed_data": DISJOINT_SEED_DATA}, sbf, ensure_ascii=False)
    finally:
        for c in disjoint_conns.values():
            c.close()

    # 2. Local SQLite native `merged_data.csv` -> feeds `bird_sqlite` native bucket
    merged_path = os.path.join(BASE_DIR, "merged_data.csv")
    if os.path.exists(merged_path):
        with open(merged_path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                q_t = (row.get("instruction") or "").strip()
                s_valid = _validate_sqlite_sql(row.get("query") or "")
                if not q_t or not s_valid:
                    stats["skipped_invalid"] += 1
                    continue
                sc = _dict_to_sqlite_schema(row.get("database") or "")
                if sc is None:
                    try:
                        parsed = sqlglot.parse_one(s_valid, read="sqlite")
                        sc = extract_multi_table_schema_from_sql(parsed, db_id="native_db")
                    except Exception:
                        sc = None
                if sc is not None:
                    _add_to_bucket("bird_sqlite", q_t, sc, s_valid)

    # 3. Optional Hugging Face streaming (`--use-hf`): BIRD-SQL (45%) + Open SQLite Synthetic (25%)
    if use_hf:
        try:
            from datasets import load_dataset
            for bird_id in ("xu3kev/BIRD-SQL-data-train", "birdsql/bird23-train-filtered"):
                try:
                    ds_bird = load_dataset(bird_id, split="train", streaming=True)
                    for row in ds_bird:
                        if stats["bird_sqlite"] >= bird_limit:
                            break
                        q_t = str(row.get("question") or row.get("instruction") or "").strip()
                        ev_t = str(row.get("evidence") or "").strip()
                        if ev_t:
                            q_t = f"{q_t} (Hint: {ev_t})"
                        s_valid = _validate_sqlite_sql(str(row.get("SQL") or row.get("sql") or row.get("query") or ""))
                        if not q_t or not s_valid:
                            continue
                        ddl_raw = str(row.get("schema") or row.get("context") or "")
                        sc = _ddl_text_to_schema_dict(ddl_raw, db_name=str(row.get("db_id") or "bird_db"), fallback_sql=s_valid)
                        _add_to_bucket("bird_sqlite", q_t, sc, s_valid)
                    if stats["bird_sqlite"] >= bird_limit // 2:
                        break
                except Exception:
                    continue
        except Exception as e:
            print(f"[Warn] Skipping HF BIRD stream ({e})")

        try:
            from datasets import load_dataset
            ds_gretel = load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True)
            for row in ds_gretel:
                if stats["open_sqlite"] >= open_sqlite_limit:
                    break
                q_t = str(row.get("sql_prompt") or row.get("question") or "").strip()
                s_valid = _validate_sqlite_sql(str(row.get("sql") or ""))
                if not q_t or not s_valid:
                    continue
                sc = _ddl_text_to_schema_dict(str(row.get("sql_context") or ""), db_name="gretel_sqlite", fallback_sql=s_valid)
                _add_to_bucket("open_sqlite", q_t, sc, s_valid)
        except Exception as e:
            print(f"[Warn] Skipping HF Gretel stream ({e})")

    if use_sqale or use_hf:
        try:
            from datasets import load_dataset
            limit_sq = sqale_limit if use_sqale else max(0, open_sqlite_limit - stats["open_sqlite"])
            if limit_sq > 0:
                ds_sq = load_dataset("trl-lab/SQaLe-text-to-SQL-dataset", split="train", streaming=True)
                added_sq = 0
                for row in ds_sq:
                    if added_sq >= limit_sq:
                        break
                    q_t = str(row.get("question", "")).strip()
                    s_valid = _validate_sqlite_sql(str(row.get("query", "")))
                    if not q_t or not s_valid:
                        stats["skipped_invalid"] += 1
                        continue
                    try:
                        parsed = sqlglot.parse_one(s_valid, read="sqlite")
                        sc = extract_multi_table_schema_from_sql(parsed, db_id="sqale_db")
                        _add_to_bucket("open_sqlite", q_t, sc, s_valid)
                        added_sq += 1
                    except Exception:
                        stats["skipped_invalid"] += 1
        except Exception as e:
            print(f"[Warn] Skipping SQaLe stream ({e})")

    # 4. Local spider_text_sql.csv -> Hard / Extra Hard ONLY, strictly capped to <=10%
    spider_path = os.path.join(BASE_DIR, "spider_text_sql.csv")
    if os.path.exists(spider_path):
        with open(spider_path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                q_t = (row.get("text_query") or "").strip()
                s_raw = (row.get("sql_command") or "").strip()
                s_valid = _validate_sqlite_sql(s_raw)
                if not q_t or not s_valid:
                    stats["skipped_invalid"] += 1
                    continue
                if not _is_hard_spider_sql(s_valid):
                    stats["skipped_easy_spider"] += 1
                    continue
                try:
                    parsed = sqlglot.parse_one(s_valid, read="sqlite")
                    sc = extract_multi_table_schema_from_sql(parsed, db_id="spider_db")
                    _add_to_bucket("spider_hard", q_t, sc, s_valid)
                except Exception:
                    stats["skipped_invalid"] += 1

    rng = random.Random(seed)
    for b_list in buckets.values():
        rng.shuffle(b_list)

    # 5. Rebalance 4-way mix: non-Spider validation split + <=10% Spider train cap + ~20-25% anti-failure share
    anti_raw = buckets["anti_failure"]
    core_non_spider = buckets["bird_sqlite"] + buckets["open_sqlite"]
    if len(anti_raw) >= 800:
        anti_train_pool = list(anti_raw)
    elif core_non_spider and anti_raw:
        target_anti = max(len(anti_raw), int(0.25 * len(core_non_spider)))
        anti_train_pool = (anti_raw * ((target_anti // len(anti_raw)) + 1))[:target_anti]
    else:
        anti_train_pool = list(anti_raw)

    # Non-Spider validation split prevents Spider leakage into val perplexity
    val_bird_n = max(1, int(len(buckets["bird_sqlite"]) * val_ratio)) if len(buckets["bird_sqlite"]) > 10 else 0
    val_open_n = max(1, int(len(buckets["open_sqlite"]) * val_ratio)) if len(buckets["open_sqlite"]) > 10 else 0
    val_anti_n = min(120, max(1, int(len(anti_raw) * 0.06))) if len(anti_raw) >= 12 else 0

    val_records = (
        buckets["bird_sqlite"][:val_bird_n]
        + buckets["open_sqlite"][:val_open_n]
        + anti_raw[:val_anti_n]
    )
    val_anti_set = {(r["messages"][1]["content"], r["messages"][2]["content"]) for r in anti_raw[:val_anti_n]}
    train_non_spider = (
        buckets["bird_sqlite"][val_bird_n:]
        + buckets["open_sqlite"][val_open_n:]
        + [r for r in anti_train_pool if (r["messages"][1]["content"], r["messages"][2]["content"]) not in val_anti_set]
    )

    spider_cap = max(20, int(0.10 * max(1, len(train_non_spider))))
    spider_train = buckets["spider_hard"][:spider_cap]
    train_records = train_non_spider + spider_train

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    train_path = os.path.join(output_dir, "train.jsonl")
    val_path = os.path.join(output_dir, "val.jsonl")
    for path, items in ((train_path, train_records), (val_path, val_records)):
        with open(path, "w", encoding="utf-8") as fh:
            for rec in items:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats["anti_failure_upsampled"] = len(anti_train_pool)
    stats["spider_hard_kept"] = len(spider_train)
    stats["total_records"] = len(train_records) + len(val_records)
    stats["train_records"] = len(train_records)
    stats["val_records"] = len(val_records)
    return train_path, val_path, stats


class CompletionOnlyChatMLCollator:
    """Masks system/schema/question tokens to -100 so loss optimizes only SQL assistant tokens."""

    def __init__(self, tokenizer: Any, pad_token_id: int):
        self.tokenizer = tokenizer
        self.pad_token_id = int(pad_token_id)
        self.marker_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids: List[List[int]] = []
        batch_mask: List[List[int]] = []
        batch_labels: List[List[int]] = []
        m_len = len(self.marker_ids)

        for f in features:
            ids = list(f["input_ids"])
            att = list(f.get("attention_mask") or [1] * len(ids))
            labels = [-100] * len(ids)
            start_pos = -1
            for idx in range(len(ids) - m_len, -1, -1):
                if ids[idx: idx + m_len] == self.marker_ids:
                    start_pos = idx + m_len
                    break
            if start_pos != -1:
                for idx in range(start_pos, len(ids)):
                    labels[idx] = ids[idx]
            else:
                labels = list(ids)

            pad_n = max_len - len(ids)
            if pad_n > 0:
                ids = ids + [self.pad_token_id] * pad_n
                att = att + [0] * pad_n
                labels = labels + [-100] * pad_n
            batch_ids.append(ids)
            batch_mask.append(att)
            batch_labels.append(labels)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def write_ollama_modelfile(gguf_path: str, out_dir: str = DEFAULT_QWEN_DIR) -> str:
    """Writes ChatML `Modelfile` matching `qwen_helper.py` into `checkpoints/qwen_sql_writer`."""
    os.makedirs(out_dir, exist_ok=True)
    mf_path = os.path.join(out_dir, "Modelfile")
    modelfile_txt = (
        f'FROM "{os.path.abspath(gguf_path)}"\n'
        'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}'
        '{{- range .Messages }}\n<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{- end }}'
        '<|im_start|>assistant\n"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 2048\n"
    )
    with open(mf_path, "w", encoding="utf-8") as fh:
        fh.write(modelfile_txt)
    return mf_path


def evaluate_disjoint_val_ex(merged_dir: str, val_jsonl: str, limit: int = 80) -> float:
    """Evaluates Strict Execution Accuracy over held-out disjoint validation pairs after Stage 4A SFT."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = []
    if os.path.exists(val_jsonl):
        with open(val_jsonl, "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("db_key") in DISJOINT_SCHEMAS:
                        rows.append(rec)
    if not rows:
        return 0.0
    rows = rows[:limit]
    conns = {dk: _create_disjoint_conn(dk) for dk in DISJOINT_SCHEMAS}
    tok = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(merged_dir, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    mdl.eval()
    passed = 0
    try:
        for r in rows:
            prompt_txt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
            inp = tok(prompt_txt, return_tensors="pt").to(mdl.device)
            with torch.no_grad():
                out = mdl.generate(**inp, max_new_tokens=160, do_sample=False)
            pred = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            pred = pred.split(";")[0].strip()
            conn = conns[r["db_key"]]
            g_ok, _, g_rows, _ = execute_query(conn, r["messages"][2]["content"], read_only=True)
            p_ok, _, p_rows, _ = execute_query(conn, pred, read_only=True)
            if g_ok and p_ok and sorted(tuple(str(x) for x in row) for row in g_rows) == sorted(tuple(str(x) for x in row) for row in p_rows):
                passed += 1
    finally:
        for c in conns.values():
            c.close()
    ex = round(100.0 * passed / len(rows), 2)
    print(f"[+] Held-out Disjoint Validation Strict EX: {passed}/{len(rows)} ({ex}%)")
    return ex


def run_qlora_training(
    train_jsonl: str,
    val_jsonl: str,
    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    adapter_out: str = DEFAULT_LORA_OUT,
    merged_out: str = DEFAULT_MERGED_OUT,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    learning_rate: float = 8e-5,
    max_seq_len: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> str:
    """Runs Stage 4A 4-bit QLoRA fine-tuning with completion-only loss masking, best-checkpoint selection, and weight merge."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA 4-bit training requires an NVIDIA CUDA GPU (`torch.cuda.is_available()` is False). "
            "Run this script on a GPU machine (e.g. Colab T4/A100 or Kaggle), then copy the exported GGUF "
            "to `checkpoints/qwen_sql_writer/`."
        )

    try:
        import gc
        import inspect
        from datasets import load_dataset
        from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        import trl
        from trl import SFTTrainer
        ConfigCls = getattr(trl, "SFTConfig", TrainingArguments)
    except ImportError as exc:
        raise RuntimeError(
            f"Missing QLoRA training dependency ({exc}). Install with:\n"
            "  pip install transformers peft trl bitsandbytes accelerate datasets"
        ) from exc

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    files_map = {"train": train_jsonl}
    if val_jsonl and os.path.exists(val_jsonl) and os.path.getsize(val_jsonl) > 0:
        files_map["validation"] = val_jsonl
    ds = load_dataset("json", data_files=files_map)

    def _tokenize_chat(example: Dict[str, Any]) -> Dict[str, Any]:
        rendered = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        tok = tokenizer(rendered, truncation=True, max_length=max_seq_len)
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"]}

    ds = ds.map(_tokenize_chat, remove_columns=ds["train"].column_names)

    os.makedirs(adapter_out, exist_ok=True)
    has_val = "validation" in ds and len(ds["validation"]) > 0
    cfg_sig = inspect.signature(ConfigCls.__init__).parameters
    cfg_kwargs: Dict[str, Any] = {
        "output_dir": adapter_out,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 25,
        "logging_steps": 25,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "paged_adamw_8bit",
        "report_to": "none",
        "max_length": max_seq_len,
        "max_seq_length": max_seq_len,
    }
    if has_val:
        cfg_kwargs["eval_strategy" if "eval_strategy" in cfg_sig else "evaluation_strategy"] = "epoch"
        cfg_kwargs["load_best_model_at_end"] = True
        cfg_kwargs["metric_for_best_model"] = "eval_loss"
    if "gradient_checkpointing" in cfg_sig:
        cfg_kwargs["gradient_checkpointing"] = True
    if "gradient_checkpointing_kwargs" in cfg_sig:
        cfg_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "dataset_kwargs" in cfg_sig:
        cfg_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "remove_unused_columns" in cfg_sig:
        cfg_kwargs["remove_unused_columns"] = False
    train_args = ConfigCls(**{k: v for k, v in cfg_kwargs.items() if k in cfg_sig})

    collator = CompletionOnlyChatMLCollator(tokenizer, pad_token_id=tokenizer.pad_token_id)
    sft_sig = inspect.signature(SFTTrainer.__init__).parameters
    sft_kwargs: Dict[str, Any] = {
        "model": model,
        "train_dataset": ds["train"],
        "eval_dataset": ds["validation"] if has_val else None,
        "peft_config": lora_cfg,
        "args": train_args,
        "data_collator": collator,
    }
    if "processing_class" in sft_sig:
        sft_kwargs["processing_class"] = tokenizer
    else:
        sft_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**sft_kwargs)
    if not use_bf16:
        for p in trainer.model.parameters():
            if p.requires_grad and p.dtype in (torch.bfloat16, torch.float16):
                p.data = p.data.to(torch.float32)
            elif p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float16)
        for b in trainer.model.buffers():
            if b.dtype == torch.bfloat16:
                b.data = b.data.to(torch.float16)
    trainer.train()
    trainer.model.save_pretrained(adapter_out)
    tokenizer.save_pretrained(adapter_out)

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    base_fp = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    merged_model = PeftModel.from_pretrained(base_fp, adapter_out).merge_and_unload()
    os.makedirs(merged_out, exist_ok=True)
    merged_model.save_pretrained(merged_out, safe_serialization=True)
    tokenizer.save_pretrained(merged_out)
    evaluate_disjoint_val_ex(merged_out, val_jsonl)
    return merged_out


def collect_on_policy_dpo_pairs(
    sft_merged_dir: str,
    train_jsonl: str,
    val_jsonl: str,
    mined_dpo_jsonl: str,
    out_dpo_jsonl: str,
    max_eval_prompts: int = 500,
    max_total_pairs: int = 1400,
    seed: int = 42,
) -> Tuple[str, int, int]:
    """
    Runs Stage 4A greedy inference on disjoint synthetic prompts, compares SQLite execution against gold,
    and blends ~45-50% real on-policy wrong-row failures with mined anti-pattern pairs.
    """
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pool: List[Dict[str, Any]] = []
    for path in (val_jsonl, train_jsonl):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        r = json.loads(ln)
                        if r.get("db_key") in DISJOINT_SCHEMAS:
                            pool.append(r)
    rng = random.Random(seed)
    rng.shuffle(pool)
    pool = pool[:max_eval_prompts]

    conns = {dk: _create_disjoint_conn(dk) for dk in DISJOINT_SCHEMAS}
    tok = AutoTokenizer.from_pretrained(sft_merged_dir, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(sft_merged_dir, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    mdl.eval()

    on_policy: List[Dict[str, Any]] = []
    seen = set()
    try:
        for r in pool:
            prompt_msgs = r["messages"][:2]
            gold_sql = r["messages"][2]["content"].strip()
            dk = r["db_key"]
            prompt_txt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            inp = tok(prompt_txt, return_tensors="pt", truncation=True, max_length=1536).to(mdl.device)
            with torch.no_grad():
                out = mdl.generate(**inp, max_new_tokens=160, do_sample=False)
            pred = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().split(";")[0].strip()
            if not pred or pred.lower() == gold_sql.lower():
                continue
            g_ok, _, g_rows, _ = execute_query(conns[dk], gold_sql, read_only=True)
            p_ok, _, p_rows, _ = execute_query(conns[dk], pred, read_only=True)
            if g_ok and g_rows:
                is_wrong = (not p_ok) or (sorted(tuple(str(x) for x in x_r) for x_r in (p_rows or [])) != sorted(tuple(str(x) for x in x_r) for x_r in g_rows))
                if is_wrong:
                    kp = (prompt_msgs[1]["content"], pred.lower())
                    if kp not in seen:
                        seen.add(kp)
                        on_policy.append({
                            "db_key": dk,
                            "source": "on_policy_sft",
                            "prompt": prompt_msgs,
                            "chosen": [{"role": "assistant", "content": gold_sql}],
                            "rejected": [{"role": "assistant", "content": pred}],
                        })
    finally:
        for c in conns.values():
            c.close()
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    mined: List[Dict[str, Any]] = []
    if os.path.exists(mined_dpo_jsonl):
        with open(mined_dpo_jsonl, "r", encoding="utf-8") as fh:
            mined = [json.loads(ln) for ln in fh if ln.strip()]
    rng.shuffle(mined)

    # Keep 45-50% on-policy pairs when available alongside mined pairs
    target_on_cap = min(len(on_policy), max_total_pairs // 2)
    on_selected = on_policy[:target_on_cap]
    mined_need = max_total_pairs - len(on_selected)
    blended = on_selected + mined[:mined_need]
    rng.shuffle(blended)

    with open(out_dpo_jsonl, "w", encoding="utf-8") as fh:
        for item in blended:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[+] Blended DPO dataset: total={len(blended)} (on_policy={len(on_selected)}, mined={len(blended) - len(on_selected)}) -> {out_dpo_jsonl}")
    return out_dpo_jsonl, len(on_selected), len(blended)


def run_dpo_training(
    sft_merged_dir: str,
    dpo_jsonl: str,
    dpo_adapter_out: str = DEFAULT_DPO_OUT,
    merged_out: str = DEFAULT_DPO_MERGED_OUT,
    epochs: int = 1,
    batch_size: int = 1,
    grad_accum: int = 16,
    learning_rate: float = 5e-6,
    beta: float = 0.1,
    rpo_alpha: Optional[float] = 0.2,
    max_seq_len: int = 1536,
    lora_r: int = 8,
    lora_alpha: int = 16,
) -> str:
    """Runs Stage 4B Execution-Grounded DPO with T4 16GB VRAM guards (`ref_model=None`, `fp16`, grad checkpointing) and saves to a separate merged folder."""
    import gc
    import inspect
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 4B DPO training requires an NVIDIA CUDA GPU (`torch.cuda.is_available()` is False).")
    if not os.path.exists(dpo_jsonl) or os.path.getsize(dpo_jsonl) == 0:
        raise RuntimeError(f"DPO dataset not found or empty: {dpo_jsonl}")

    gc.collect()
    torch.cuda.empty_cache()

    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(sft_merged_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        sft_merged_dir, quantization_config=bnb_config, torch_dtype=compute_dtype, device_map="auto", trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    raw_dpo = load_dataset("json", data_files={"train": dpo_jsonl})["train"]

    def _fmt_dpo(ex: Dict[str, Any]) -> Dict[str, str]:
        p_txt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
        return {
            "prompt": p_txt,
            "chosen": ex["chosen"][0]["content"] + tok.eos_token,
            "rejected": ex["rejected"][0]["content"] + tok.eos_token,
        }

    ds_dpo = raw_dpo.map(_fmt_dpo, remove_columns=raw_dpo.column_names)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    os.makedirs(dpo_adapter_out, exist_ok=True)
    dpo_sig = inspect.signature(DPOConfig.__init__).parameters
    dpo_cfg_kw: Dict[str, Any] = {
        "output_dir": dpo_adapter_out,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "beta": beta,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "logging_steps": 15,
        "save_strategy": "no",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit",
        "report_to": "none",
        "max_length": max_seq_len,
        "max_prompt_length": min(1280, max_seq_len - 256),
    }
    if rpo_alpha is not None and "rpo_alpha" in dpo_sig:
        dpo_cfg_kw["rpo_alpha"] = rpo_alpha
    dpo_args = DPOConfig(**{k: v for k, v in dpo_cfg_kw.items() if k in dpo_sig})
    tr_sig = inspect.signature(DPOTrainer.__init__).parameters
    tr_kw: Dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": ds_dpo,
        "peft_config": lora_cfg,
    }
    tr_kw["processing_class" if "processing_class" in tr_sig else "tokenizer"] = tok
    dpo_trainer = DPOTrainer(**tr_kw)
    if not use_bf16:
        for p in dpo_trainer.model.parameters():
            if p.requires_grad and p.dtype in (torch.bfloat16, torch.float16):
                p.data = p.data.to(torch.float32)
            elif p.dtype == torch.bfloat16:
                p.data = p.data.to(torch.float16)
    dpo_trainer.train()
    dpo_trainer.model.save_pretrained(dpo_adapter_out)
    del model, dpo_trainer
    gc.collect()
    torch.cuda.empty_cache()

    base_fp = AutoModelForCausalLM.from_pretrained(sft_merged_dir, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    dpo_merged = PeftModel.from_pretrained(base_fp, dpo_adapter_out).merge_and_unload()
    os.makedirs(merged_out, exist_ok=True)
    dpo_merged.save_pretrained(merged_out, safe_serialization=True)
    tok.save_pretrained(merged_out)
    print(f"[+] Stage 4B DPO complete & saved separately -> {merged_out}")
    return merged_out


def export_merged_and_gguf(
    merged_dir: str,
    llama_cpp_dir: Optional[str] = None,
    quant_type: str = "Q4_K_M",
    out_dir: str = DEFAULT_QWEN_DIR,
    gguf_filename: str = "Qwen-2.5-Coder-1.5B-SQL-Writer.Q4_K_M.gguf",
    register_ollama: bool = False,
    ollama_tag: str = "qwen-sql-writer",
) -> Optional[str]:
    """Converts merged HF weights to quantized GGUF via llama.cpp and optionally registers with Ollama."""
    os.makedirs(out_dir, exist_ok=True)
    final_gguf = os.path.join(out_dir, gguf_filename)

    conv_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py") if llama_cpp_dir else shutil.which("convert_hf_to_gguf.py")
    quant_bin = (
        next((p for p in [
            os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize"),
            os.path.join(llama_cpp_dir, "llama-quantize"),
        ] if llama_cpp_dir and os.path.exists(p)), None)
        or shutil.which("llama-quantize")
    )

    if not conv_script or not os.path.exists(str(conv_script)):
        print("[Info] llama.cpp `convert_hf_to_gguf.py` not found; skipped GGUF export.")
        print(f"       Merged HF weights saved at: {merged_dir}")
        return None

    f16_gguf = os.path.join(out_dir, "qwen-sql-writer-f16.gguf")
    subprocess.run(["python", str(conv_script), merged_dir, "--outfile", f16_gguf, "--outtype", "f16"], check=True)
    if quant_bin:
        subprocess.run([quant_bin, f16_gguf, final_gguf, quant_type], check=True)
        if os.path.exists(f16_gguf):
            os.remove(f16_gguf)
    else:
        os.replace(f16_gguf, final_gguf)

    mf_path = write_ollama_modelfile(final_gguf, out_dir=out_dir)
    print(f"[+] Exported GGUF -> {final_gguf}")
    print(f"[+] Wrote Modelfile -> {mf_path}")

    if register_ollama and shutil.which("ollama"):
        subprocess.run(["ollama", "create", ollama_tag, "-f", mf_path], check=True)
        print(f"[+] Registered Ollama model `{ollama_tag}`")
    return final_gguf


def main():
    parser = argparse.ArgumentParser(description="Stage 4 De-biased QLoRA + Execution-Grounded DPO Fine-Tuning & GGUF Export")
    parser.add_argument("--dry-run", action="store_true", help="Build & validate SQLite ChatML + DPO JSONL datasets only (works on CPU).")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct", help="HuggingFace Qwen model ID.")
    parser.add_argument("--use-hf", action="store_true", help="Stream BIRD-SQL + Gretel SQLite datasets from HuggingFace.")
    parser.add_argument("--use-sqale", action="store_true", help="Stream additional examples from trl-lab/SQaLe-text-to-SQL-dataset.")
    parser.add_argument("--bird-limit", type=int, default=4000, help="Max BIRD-SQL examples when --use-hf is set.")
    parser.add_argument("--open-sqlite-limit", type=int, default=2000, help="Max open synthetic SQLite examples.")
    parser.add_argument("--synth-target", type=int, default=2300, help="Max execution-verified disjoint synthetic examples across 8 domains.")
    parser.add_argument("--sqale-limit", type=int, default=2000, help="Max SQaLe rows when --use-sqale is set.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--run-dpo", action="store_true", help="Run Stage 4B Execution-Grounded DPO after Stage 4A SFT.")
    parser.add_argument("--dpo-only", action="store_true", help="Run Stage 4B DPO starting from existing `checkpoints/qwen_qlora_merged_sft`.")
    parser.add_argument("--on-policy-dpo", action="store_true", default=True, help="Blend Stage 4A greedy wrong-row failures into DPO pairs.")
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.2, help="NLL anchor weight (rpo_alpha) when supported by TRL DPOConfig.")
    parser.add_argument("--dpo-max-seq-len", type=int, default=1536, help="Max sequence length during Stage 4B DPO (T4 VRAM guard).")
    parser.add_argument("--llama-cpp-dir", default=None, help="Path to llama.cpp checkout containing convert_hf_to_gguf.py & llama-quantize.")
    parser.add_argument("--register-ollama", action="store_true", help="Run `ollama create` after exporting GGUF.")
    args = parser.parse_args()

    train_p, val_p, stats = build_qlora_dataset(
        use_hf=args.use_hf,
        bird_limit=args.bird_limit,
        open_sqlite_limit=args.open_sqlite_limit,
        synth_target=args.synth_target,
        use_sqale=args.use_sqale,
        sqale_limit=args.sqale_limit,
    )
    dpo_p = os.path.join(os.path.dirname(train_p), "dpo_train.jsonl")
    print(f"[+] Dataset built: train={stats['train_records']} ({train_p}) | val={stats['val_records']} ({val_p}) | dpo={stats.get('dpo_pairs', 0)} ({dpo_p})")
    print(f"    Breakdown: {stats}")

    if args.dry_run:
        print("[+] Dry-run complete. Inspect train.jsonl/val.jsonl/dpo_train.jsonl or run without --dry-run on a CUDA GPU.")
        return

    sft_dir = DEFAULT_MERGED_OUT
    if not args.dpo_only:
        sft_dir = run_qlora_training(
            train_p,
            val_p,
            base_model=args.base_model,
            merged_out=DEFAULT_MERGED_OUT,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            learning_rate=args.lr,
            max_seq_len=args.max_seq_len,
        )
        export_merged_and_gguf(
            sft_dir,
            llama_cpp_dir=args.llama_cpp_dir,
            gguf_filename=SFT_GGUF_FILENAME,
            register_ollama=args.register_ollama,
            ollama_tag="qwen-sql-writer-sft",
        )

    if args.run_dpo or args.dpo_only:
        dpo_src = dpo_p
        if args.on_policy_dpo:
            blended_p = os.path.join(os.path.dirname(train_p), "dpo_train_blended.jsonl")
            dpo_src, _, _ = collect_on_policy_dpo_pairs(sft_dir, train_p, val_p, dpo_p, blended_p)
        dpo_dir = run_dpo_training(
            sft_dir,
            dpo_src,
            merged_out=DEFAULT_DPO_MERGED_OUT,
            learning_rate=args.dpo_lr,
            beta=args.dpo_beta,
            rpo_alpha=args.rpo_alpha,
            max_seq_len=args.dpo_max_seq_len,
        )
        export_merged_and_gguf(
            dpo_dir,
            llama_cpp_dir=args.llama_cpp_dir,
            gguf_filename=DPO_GGUF_FILENAME,
            register_ollama=args.register_ollama,
            ollama_tag="qwen-sql-writer-dpo",
        )


if __name__ == "__main__":
    main()
