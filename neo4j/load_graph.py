"""Load the diabetes knowledge graph into Neo4j.

Usage (from the project root):  python neo4j/load_graph.py
Reads NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD / NEO4J_DATABASE from .env.
Safe to run more than once (the Cypher uses MERGE).
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

CYPHER_FILE = Path(__file__).with_name("load_graph.cypher")



def read_statements(path: Path = CYPHER_FILE) -> list[str]:
    """Split Cypher statements on semicolons outside string literals."""
    content = path.read_text(encoding="utf-8")

    # Remove full-line comments
    lines = [
        line for line in content.splitlines()
        if not line.strip().startswith("//")
    ]
    content = "\n".join(lines)

    statements = []
    current = []
    quote = None
    i = 0

    while i < len(content):
        char = content[i]

        if quote:
            current.append(char)

            # Handle escaped characters inside strings
            if char == "\\" and i + 1 < len(content):
                i += 1
                current.append(content[i])

            elif char == quote:
                quote = None

        else:
            if char in ("'", '"'):
                quote = char
                current.append(char)

            elif char == ";":
                stmt = "".join(current).strip()
                if stmt:
                    statements.append(stmt)
                current = []

            else:
                current.append(char)

        i += 1

    # Handle the last statement if it has no semicolon
    remaining = "".join(current).strip()
    if remaining:
        statements.append(remaining)

    return statements


def main() -> int:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    if not password:
        print("NEO4J_PASSWORD is missing. Fill it in your .env file.")
        return 1

    statements = read_statements()
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            for i, stmt in enumerate(statements, 1):
                try:
                    session.run(stmt).consume()
                except Exception as e:
                    print(f"\nStatement {i}/{len(statements)} failed:")
                    print(e)
                    print("\nFull Cypher statement:")
                    print(repr(stmt))
                    return 1
            nodes = session.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"]
            rels = session.run("MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS c").single()["c"]
    print(f"Done. {len(statements)} statements ran. Graph has {nodes} nodes and {rels} relationships.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
