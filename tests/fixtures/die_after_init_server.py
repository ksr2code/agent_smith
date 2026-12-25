"""A minimal stdio MCP server that dies right after the initialize.

No SDK: it reads one JSON line, answers the initialize request, and
then exits hard, so the client survives the handshake but finds nothing
to list. Used to pin the CLI's continue-without-tools path for a
server that dies mid-handshake.
"""

import json
import os
import sys


def main() -> None:
    """Answer one initialize request, then exit hard."""
    request = json.loads(sys.stdin.readline())
    reply = {
        "jsonrpc": "2.0",
        "id": request["id"],
        "result": {
            "protocolVersion": request["params"]["protocolVersion"],
            "capabilities": {},
            "serverInfo": {"name": "die-after-init", "version": "0"},
        },
    }
    print(json.dumps(reply), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
