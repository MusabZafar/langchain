"""Read-only, bounded database tools for the classroom example."""

import re
import sqlite3
from time import monotonic
from typing import Literal

from langchain_core.tools import tool
from sqlalchemy import URL, MetaData, Table, create_engine, event, func, select
from sqlalchemy.pool import NullPool


def classroom(path):
    def connect():
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        deadline = monotonic() + 5
        db.set_progress_handler(lambda: int(monotonic() > deadline), 1000)
        return db

    return create_engine("sqlite://", creator=connect, poolclass=NullPool)


def mysql(host, username, password, database):
    url = URL.create(
        "mysql+mysqlconnector", username=username, password=password, host=host, database=database
    )
    engine = create_engine(url, poolclass=NullPool, connect_args={"connection_timeout": 5})

    @event.listens_for(engine, "connect")
    def limit_connection(db, _):
        with db.cursor() as cursor:
            cursor.execute("SHOW GRANTS")
            grants = [row[0].upper() for row in cursor.fetchall()]
            if not grants or any(
                not re.match(r"^GRANT (USAGE|SELECT) ON ", g) or "WITH GRANT OPTION" in g
                for g in grants
            ):
                raise ValueError(
                    "Use a dedicated SELECT-only account without roles or grant privileges."
                )
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
            cursor.execute("SET SESSION MAX_EXECUTION_TIME=5000")

    return engine


def read_tool(engine, table_name):
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", table_name):
        raise ValueError("Choose one table in this database.")
    table = Table(table_name, MetaData(), autoload_with=engine, resolve_fks=False)
    columns = list(table.c.keys())

    @tool
    def read_rows(
        operation: Literal["rows", "count", "avg", "sum", "min", "max"] = "rows",
        column: str = "",
        filter_column: str = "",
        comparison: Literal["=", "<", ">", "<=", ">="] = "=",
        value: str = "",
        sort_by: str = "",
        descending: bool = False,
    ) -> list[dict]:
        """Read up to 25 rows or aggregate one column. Optional filter uses one column and a literal value."""
        if any(name and name not in columns for name in (column, filter_column, sort_by)):
            raise ValueError("Unknown column")
        if operation == "rows":
            statement = select(table.c[column] if column else table)
            if sort_by:
                sort = table.c[sort_by]
                statement = statement.order_by(sort.desc() if descending else sort.asc())
        elif operation == "count":
            statement = select(func.count()).select_from(table)
        else:
            if not column:
                raise ValueError("An aggregate needs a column")
            aggregate = {"avg": func.avg, "sum": func.sum, "min": func.min, "max": func.max}[
                operation
            ]
            statement = select(aggregate(table.c[column]).label(operation))
        if filter_column:
            col = table.c[filter_column]
            condition = {
                "=": col == value,
                "<": col < value,
                ">": col > value,
                "<=": col <= value,
                ">=": col >= value,
            }[comparison]
            statement = statement.where(condition)
        with engine.connect() as conn:
            return [
                {k: str(v)[:512] for k, v in row.items()}
                for row in conn.execute(statement.limit(25)).mappings()
            ]

    return read_rows, columns
