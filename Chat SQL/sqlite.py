"""Seed the bundled classroom example without overwriting existing grades."""

import sqlite3
from pathlib import Path

DATABASE = Path(__file__).with_name("student.db")
ROWS = [
    ("Ahmed", "Data Science", "A", 90),
    ("Fatima", "Data Science", "B", 100),
    ("Zain", "Data Science", "A", 86),
    ("Ayesha", "DEVOPS", "A", 50),
    ("Bilal", "DEVOPS", "A", 35),
]


def seed(path=DATABASE):
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS STUDENT(NAME TEXT, CLASS TEXT, SECTION TEXT, MARKS INTEGER)"
            )
            for row in ROWS:
                connection.execute(
                    "INSERT INTO STUDENT SELECT ?, ?, ?, ? WHERE NOT EXISTS "
                    "(SELECT 1 FROM STUDENT WHERE NAME=? AND CLASS=? AND SECTION=?)",
                    (*row, *row[:3]),
                )
    finally:
        connection.close()


if __name__ == "__main__":
    seed()
