import argparse
import json
import platform
import sqlite3


def main():
    parser = argparse.ArgumentParser(prog="metallab")
    parser.add_argument("command", choices=["doctor"])
    parser.parse_args()
    print(json.dumps({"machine": platform.machine(), "system": platform.system(), "sqlite": sqlite3.sqlite_version}))
