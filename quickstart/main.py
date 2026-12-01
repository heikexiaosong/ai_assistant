import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

# 1. 从当前目录及上级目录查找 .env；若已设置系统环境变量则保持原值
# 如需指定固定路径，可传：load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
load_dotenv()


def get_neo4j_config() -> tuple[str, tuple[str, str], str]:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    user = os.getenv("NEO4J_USER", "neo4j").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip()

    if not password:
        raise ValueError("缺少环境变量 NEO4J_PASSWORD，请在系统环境或 .env 文件中配置")

    return uri, (user, password), database


URI, AUTH, DATABASE = get_neo4j_config()

with GraphDatabase.driver(URI, auth=AUTH) as driver:
    driver.verify_connectivity()
    records, _, _ = driver.execute_query(
        "RETURN 1 AS ok",
        database_=DATABASE,
    )
    print("连接成功:", records[0]["ok"])
