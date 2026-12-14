"""Separate Neo4j setup and QA connections. Use a dedicated demo database."""

import re

from langchain_neo4j import Neo4jGraph

from . import required


def movie_writer():
    return Neo4jGraph(
        url=required("NEO4J_URI"),
        username=required("NEO4J_WRITER_USERNAME"),
        password=required("NEO4J_WRITER_PASSWORD"),
        refresh_schema=False,
        timeout=60,
    )


def bounded_match(query):
    statement = query.strip().removesuffix(";").strip()
    if (
        not re.match(r"^MATCH\s", statement, re.I)
        or not re.search(r"\bRETURN\b", statement, re.I)
        or re.search(
            r";|//|/\*|\b(?:CREATE|DROP|SET|REMOVE|DELETE|MERGE|FOREACH|CALL|LOAD|UNION|INSERT|FINISH)\b",
            statement,
            re.I,
        )
    ):
        raise ValueError("Only a single read-only MATCH query is supported.")
    # The database role enforces read-only access. This wrapper also caps the response.
    return "CALL { " + statement + " } RETURN * LIMIT 25"


class MovieReader(Neo4jGraph):
    def __init__(self):
        super().__init__(
            url=required("NEO4J_URI"),
            username=required("NEO4J_READER_USERNAME"),
            password=required("NEO4J_READER_PASSWORD"),
            timeout=8,
            refresh_schema=False,
        )
        try:
            roles = super().query("SHOW CURRENT USER YIELD roles RETURN roles")[0]["roles"]
            if "reader" not in roles or set(roles) - {"PUBLIC", "reader"}:
                raise ValueError("Use the dedicated Neo4j reader role only.")
            self.refresh_schema()
        except Exception:
            self.close()
            raise

    def query(self, query, params=None, **kwargs):
        return super().query(bounded_match(query), params=params or {}, **kwargs)
