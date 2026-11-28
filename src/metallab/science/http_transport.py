"""One bounded HTTP exchange in a short-lived, controller-supervised process."""

import http.client
import json
import sys


def read_response(conn, method, path, body, cap):
    try:
        conn.request(
            method,
            path,
            body=body,
            headers={
                "Accept": "application/json,text/plain,text/html",
                "Content-Type": "application/json",
                "User-Agent": "MetalLab/1",
            },
        )
        response = conn.getresponse()
        declared = response.getheader("Content-Length")
        if response.status != 200 or (declared and int(declared) > cap):
            raise ValueError("The remote endpoint rejected, redirected or exceeded the request.")
        content = response.read(cap + 1)
        if len(content) > cap:
            raise ValueError("The response exceeded its authorized size.")
        return content
    finally:
        conn.close()


def main():
    data = json.load(sys.stdin)
    transport = http.client.HTTPSConnection if data["tls"] else http.client.HTTPConnection
    connection = transport(data["host"], data["port"], timeout=4)
    payload = read_response(connection, data["method"], data["path"], data["body"], data["cap"])
    sys.stdout.buffer.write(payload)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, http.client.HTTPException):
        sys.exit(2)
