import asyncio
import os
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage

# Load environment variables
load_dotenv()

SERVERS = { 
    "math": {
        "transport": "stdio",
           "command": r"C:\Users\Zaeem Hassan\.local\bin\uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            r"D:\Building_MCP_SERVER\local.py"
       ]
    },
    "manim-server": {
        "transport": "stdio",
        "command": "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
        "args": [
        "/Users/nitish/desktop/manim-mcp-server/src/manim_server.py"
      ],
        "env": {
        "MANIM_EXECUTABLE": "/Library/Frameworks/Python.framework/Versions/3.11/bin/manim"
      }
    }
}

async def main():
    # 1️⃣ Initialize MCP client (no start_all needed)
    client = MultiServerMCPClient(SERVERS)

    # 2️⃣ Get available tools
    tools = await client.get_tools()
    named_tools = {tool.name: tool for tool in tools}
    print("🧰 Available tools:", list(named_tools.keys()))

    # 3️⃣ Initialize Groq chat model
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0.7,
    )

    # 4️⃣ Bind tools to the LLM
    llm_with_tools = llm.bind_tools(tools)

    # 5️⃣ Example prompt
    user_prompt = "What is the subtraction of 15 and 7?"

    # Ask LLM
    response = await llm_with_tools.ainvoke([HumanMessage(content=user_prompt)])
    print("\n🤖 LLM Raw Response:", response.content)

    # If LLM didn't decide to use a tool
    if not getattr(response, "tool_calls", None):
        print("\n💬 LLM Reply:", response.content)
        return

    # Extract tool info
    selected_tool = response.tool_calls[0]["name"]
    selected_tool_args = response.tool_calls[0]["args"]
    tool_call_id = response.tool_calls[0]["id"]
    print(f"🔧 Selected tool: {selected_tool} | Args: {selected_tool_args}")

    # Call MCP tool
    tools_result = await named_tools[selected_tool].ainvoke(selected_tool_args)
    print(f"🔢 Tool Result: {tools_result}")

    # Send tool result back to LLM
    tool_message = ToolMessage(
        tool_call_id=tool_call_id,
        tool_name=selected_tool,
        content=str(tools_result)
    )

    final_response = await llm_with_tools.ainvoke([
        HumanMessage(content=user_prompt),
        response,
        tool_message
    ])

    print("\n📘 Final Response:", final_response.content)

if __name__ == "__main__":
    asyncio.run(main())
