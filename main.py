# main.py

import asyncio
import logging

# Configure logging for the application
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

# Import the graph builder functions (use absolute import so script can be run directly)
from graph_builder import build_resume_graph, run_interactive_session

async def main():
    """Main function to build and run the resume builder graph."""
    # Build the graph
    compiled_graph = build_resume_graph()

    # Run the interactive session
    await run_interactive_session(compiled_graph)

if __name__ == "__main__":
    asyncio.run(main())
