#!/usr/bin/env python
"""Run the Chief Resident API server."""

import uvicorn

from api.config import get_settings


def main():
    """Start the API server."""
    settings = get_settings()
    
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
