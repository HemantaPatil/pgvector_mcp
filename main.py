#!/usr/bin/env python3

import asyncio
import json
import sys
import os
from pathlib import Path
from typing import Any, Dict, List

import asyncpg
from mcp.server.models import InitializationOptions
import mcp.types as types
from mcp.server import NotificationOptions, Server
import mcp.server.stdio


class PgVectorServer:
    def __init__(self):
        self.server = Server("pgvector")
        self.pool = None
        self.config = self._load_config()
        self._setup_handlers()
        
    def _load_config(self) -> Dict[str, Any]:
        config_path = Path(__file__).parent / "config.json"
        try:
            with open(config_path) as f:
                return json.load(f)
        except Exception as e:
            print(f"Failed to load config: {e}", file=sys.stderr)
            return {
                "database": {
                    "host": "localhost",
                    "port": 6024,
                    "database": "langchain",
                    "user": "langchain", 
                    "password": "langchain",
                    "min_pool_size": 1,
                    "max_pool_size": 10
                }
            }
        
    async def connect_db(self):
        if self.pool is None:
            try:
                db_config = self.config["database"]
                self.pool = await asyncpg.create_pool(
                    host=db_config["host"],
                    port=db_config["port"],
                    database=db_config["database"], 
                    user=db_config["user"],
                    password=db_config["password"],
                    min_size=db_config["min_pool_size"],
                    max_size=db_config["max_pool_size"]
                )
            except Exception as e:
                print(f"Database connection failed: {e}", file=sys.stderr)
                
    def _setup_handlers(self):
        @self.server.list_tools()
        async def handle_list_tools() -> List[types.Tool]:
            return [
                types.Tool(
                    name="list_tables",
                    description="List all tables in the pgvector database",
                    inputSchema={
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                ),
                types.Tool(
                    name="execute_sql",
                    description="Execute a SQL query on the pgvector database",
                    inputSchema={
                        "type": "object", 
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "SQL query to execute"
                            }
                        },
                        "required": ["query"]
                    }
                ),
                types.Tool(
                    name="create_vector_table",
                    description="Create a table with vector column for embeddings",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "table_name": {
                                "type": "string",
                                "description": "Name of the table"
                            },
                            "vector_dimensions": {
                                "type": "integer", 
                                "description": "Number of vector dimensions",
                                "default": 1536
                            }
                        },
                        "required": ["table_name"]
                    }
                ),
                types.Tool(
                    name="vector_search",
                    description="Search for similar vectors using pgvector",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "table_name": {
                                "type": "string",
                                "description": "Table to search in"
                            },
                            "query_vector": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Query vector for similarity search"
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Number of results to return",
                                "default": 10
                            }
                        },
                        "required": ["table_name", "query_vector"]
                    }
                )
            ]

        @self.server.call_tool()
        async def handle_call_tool(name: str, arguments: Dict[str, Any]) -> List[types.TextContent]:
            await self.connect_db()
            
            if not self.pool:
                return [types.TextContent(
                    type="text",
                    text="Error: Could not connect to database. Make sure PostgreSQL is running."
                )]
                
            try:
                if name == "list_tables":
                    return await self.list_tables()
                elif name == "execute_sql":
                    return await self.execute_sql(arguments["query"])
                elif name == "create_vector_table":
                    return await self.create_vector_table(
                        arguments["table_name"],
                        arguments.get("vector_dimensions", 1536)
                    )
                elif name == "vector_search":
                    return await self.vector_search(
                        arguments["table_name"],
                        arguments["query_vector"], 
                        arguments.get("limit", 10)
                    )
                else:
                    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]
                    
            except Exception as e:
                return [types.TextContent(type="text", text=f"Error: {str(e)}")]

    async def list_tables(self) -> List[types.TextContent]:
        conn = await self.pool.acquire()
        try:
            rows = await conn.fetch("""
                SELECT tablename FROM pg_tables 
                WHERE schemaname = 'public'
                ORDER BY tablename
            """)
            tables = [row["tablename"] for row in rows]
            return [types.TextContent(
                type="text", 
                text=f"Tables: {json.dumps(tables, indent=2)}"
            )]
        finally:
            await self.pool.release(conn)
            
    async def execute_sql(self, query: str) -> List[types.TextContent]:
        conn = await self.pool.acquire()
        try:
            if query.strip().upper().startswith(("SELECT", "WITH")):
                rows = await conn.fetch(query)
                result = [dict(row) for row in rows]
                return [types.TextContent(
                    type="text",
                    text=json.dumps(result, default=str, indent=2)
                )]
            else:
                result = await conn.execute(query)
                return [types.TextContent(
                    type="text",
                    text=f"Query executed: {result}"
                )]
        finally:
            await self.pool.release(conn)
            
    async def create_vector_table(self, table_name: str, dimensions: int) -> List[types.TextContent]:
        conn = await self.pool.acquire()
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id SERIAL PRIMARY KEY,
                    content TEXT,
                    embedding vector({dimensions})
                )
            """)
            return [types.TextContent(
                type="text",
                text=f"Created table {table_name} with {dimensions}-dimensional vectors"
            )]
        finally:
            await self.pool.release(conn)
            
    async def vector_search(self, table_name: str, query_vector: List[float], limit: int) -> List[types.TextContent]:
        conn = await self.pool.acquire()
        try:
            rows = await conn.fetch(f"""
                SELECT *, embedding <=> $1 AS distance
                FROM {table_name}
                ORDER BY embedding <=> $1
                LIMIT $2
            """, query_vector, limit)
            result = [dict(row) for row in rows]
            return [types.TextContent(
                type="text",
                text=json.dumps(result, default=str, indent=2)
            )]
        finally:
            await self.pool.release(conn)


async def main():
    server = PgVectorServer()
    
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="pgvector",
                server_version="0.1.0",
                capabilities=server.server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())
