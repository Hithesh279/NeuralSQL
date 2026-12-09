"""
demo.py: Interactive CLI & Quickstart script for the From-Scratch Text-to-SQL Engine.
Run:
    python demo.py
Or with custom arguments:
    python demo.py --db hr --prompt "Find all employees with salary > 60000"
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

from preprocessor import TokenizerVocab
from data_generator import SCHEMAS
from model import load_model_from_checkpoint
from train import run_training_pipeline
from inference import BeamSearchDecoder, create_sqlite_sandbox, execute_dry_run

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="Text-to-SQL Engine Demo")
    parser.add_argument(
        "--db",
        type=str,
        default="hr",
        choices=list(SCHEMAS.keys()),
        help=f"Database schema to use ({', '.join(SCHEMAS.keys())})",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Find the name and salary of employees with salary greater than 50000",
        help="Natural language prompt to translate into SQL",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a fresh model before running inference",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(BASE_DIR, "checkpoints", "best_model.pt"),
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--sql-only",
        action="store_true",
        help="Only print the exact SQL string (no headers or debug info)",
    )
    args = parser.parse_args()

    schema_dict = SCHEMAS[args.db]
    if not args.sql_only:
        print("=" * 70)
        print("FROM-SCRATCH TEXT-TO-SQL ENGINE")
        print("=" * 70)
        print(f"Target Database : {args.db.upper()}")
        print(f"Tables          : {list(schema_dict['tables'].keys())}")
        print(f"User Prompt     : {args.prompt}")
        print("-" * 70)

    # 1. Train or load model
    vocab = TokenizerVocab()
    vocab_path = os.path.join(BASE_DIR, "checkpoints", "vocab.json")
    if args.train:
        print("Training model from random weights...")
        model, vocab, _ = run_training_pipeline(
            num_samples=64,
            epochs=25,
            batch_size=4,
            checkpoint_path=args.checkpoint,
        )
    else:
        if os.path.exists(vocab_path):
            vocab.load(vocab_path)
            if not args.sql_only:
                print(f"Loaded vocabulary from {vocab_path} (vocab size: {vocab.vocab_size})")
        else:
            corpus = [
                "select id name salary age dept_id budget title from employees departments where > < = order by asc desc",
                args.prompt,
            ]
            vocab.build_vocab(corpus)

        model, loaded, info = load_model_from_checkpoint(
            vocab=vocab,
            checkpoint_path=args.checkpoint,
            default_d_model=256,
            default_dim_feedforward=1024,
            map_location="cpu",
        )
        if not args.sql_only:
            if loaded:
                print(f"Successfully loaded trained weights from {args.checkpoint}")
            else:
                print(f"Notice: Running with initialized weights ({info or 'no checkpoint found'}).")
        model.eval()

    # 2. Run Inference
    decoder = BeamSearchDecoder(model, vocab, beam_size=5, max_steps=15)
    result = decoder.decode(args.prompt, schema_dict, use_execution_guidance=True)

    if args.sql_only:
        print(result['predicted_sql'])
        return

    print("\n--- INFERENCE RESULTS ---")
    print(f"Predicted SQL       : {result['predicted_sql']}")
    print(f"Extracted Values    : {result['extracted_values']}")
    print(f"Execution Guided    : {'PASSED' if result['execution_guided_passed'] else 'RAW AST'}")
    print(f"Top Beam Candidates : {len(result['candidates'])}")
    for i, c in enumerate(result['candidates'][:3], 1):
        print(f"  [{i}] {c['sql']} (score: {c['score']:.2f})")

    # 3. Dry-run execution against SQLite Sandbox
    conn = create_sqlite_sandbox(schema_dict)
    passed, err = execute_dry_run(conn, result['predicted_sql'])
    print(f"\nSQLite Sandbox Verification: {'SUCCESS' if passed else 'FAILED'}")
    if err:
        print(f"Details: {err}")
    conn.close()
    print("=" * 70)


if __name__ == "__main__":
    main()
