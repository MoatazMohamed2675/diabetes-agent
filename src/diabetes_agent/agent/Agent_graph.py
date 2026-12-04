
from pathlib import Path

from diabetes_agent.agent.agent import build_agent


def visualize_agent():
    # Build the compiled LangGraph agent
    agent = build_agent()

    # Get the graph representation
    graph = agent.get_graph()

    # Save Mermaid source in the same folder
    output_dir = Path(__file__).resolve().parent

    mermaid_file = output_dir / "agent_graph.mmd"
    mermaid_file.write_text(
        graph.draw_mermaid(),
        encoding="utf-8"
    )

    # Save PNG in the same folder
    png_file = output_dir / "agent_graph.png"
    png_data = graph.draw_mermaid_png()
    png_file.write_bytes(png_data)

    print(f"Mermaid file saved: {mermaid_file}")
    print(f"PNG image saved: {png_file}")


if __name__ == "__main__":
    visualize_agent()
