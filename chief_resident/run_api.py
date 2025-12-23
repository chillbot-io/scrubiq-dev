#!/usr/bin/env python
"""Run the Chief Resident API server."""

import uvicorn


def main():
    """Start the API server."""
    uvicorn.run(
        "chief_resident.api.app:app",
        host="127.0.0.1",
        port=8741,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
