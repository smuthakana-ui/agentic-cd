import json
import subprocess
import sys
import logging
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
import asyncio
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TransportType(Enum):
    """Supported transport types for MCP"""
    STDIO = "stdio"
    SSE = "sse"
    WEBSOCKET = "websocket"


@dataclass
class MCPServerConfig:
    """Configuration for MCP server connection"""
    command: str
    args: List[str] = None
    env: Dict[str, str] = None
    transport_type: TransportType = TransportType.STDIO

    def __post_init__(self):
        if self.args is None:
            self.args = []
        if self.env is None:
            self.env = {}


@dataclass
class ToolDefinition:
    """Definition of an MCP tool"""
    name: str
    description: str
    inputSchema: Dict[str, Any]


@dataclass
class ResourceDefinition:
    """Definition of an MCP resource"""
    uri: str
    name: str
    description: str
    mimeType: str


@dataclass
class PromptDefinition:
    """Definition of an MCP prompt"""
    name: str
    description: str
    arguments: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.arguments is None:
            self.arguments = []


class StdioTransport:
    """Handles stdio-based communication with MCP server"""

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.request_id = 0

    async def connect(self) -> None:
        """Start the MCP server process"""
        try:
            self.process = subprocess.Popen(
                [self.config.command] + self.config.args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env={**sys.os.environ, **self.config.env}
            )
            logger.info(f"✓ Started MCP server: {self.config.command}")
        except Exception as e:
            logger.error(f"✗ Failed to start MCP server: {e}")
            raise

    async def send_request(self, method: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Send a request to the MCP server and receive response"""
        if not self.process:
            raise RuntimeError("Transport not connected")

        self.request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
            "params": params or {}
        }

        try:
            request_json = json.dumps(request)
            logger.debug(f"Sending request: {request_json}")
            
            self.process.stdin.write(request_json + "\n")
            self.process.stdin.flush()

            # Read response
            response_line = self.process.stdout.readline()
            if not response_line:
                raise RuntimeError("No response from MCP server")

            response = json.loads(response_line)
            logger.debug(f"Received response: {response}")

            if "error" in response:
                raise RuntimeError(f"MCP Error: {response['error']}")

            return response.get("result", {})
        except json.JSONDecodeError as e:
            logger.error(f"✗ Failed to parse response: {e}")
            raise
        except Exception as e:
            logger.error(f"✗ Request failed: {e}")
            raise

    async def disconnect(self) -> None:
        """Close the MCP server process"""
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
                logger.info("✓ MCP server disconnected")
            except subprocess.TimeoutExpired:
                self.process.kill()
                logger.warning("⚠ MCP server forcefully terminated")


class MCPClient:
    """Main client for interacting with MCP servers"""

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self.transport: Optional[StdioTransport] = None
        self.tools: List[ToolDefinition] = []
        self.resources: List[ResourceDefinition] = []
        self.prompts: List[PromptDefinition] = []

    async def connect(self) -> None:
        """Connect to the MCP server"""
        try:
            self.transport = StdioTransport(self.config)
            await self.transport.connect()

            # Initialize the connection
            await self.transport.send_request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "agentic-cd-client",
                    "version": "1.0.0"
                }
            })

            logger.info("✓ Successfully connected to MCP server")
        except Exception as e:
            logger.error(f"✗ Connection failed: {e}")
            raise

    async def list_tools(self) -> List[ToolDefinition]:
        """List all available tools from the server"""
        try:
            response = await self.transport.send_request("tools/list")
            self.tools = [
                ToolDefinition(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    inputSchema=tool.get("inputSchema", {})
                )
                for tool in response.get("tools", [])
            ]
            logger.info(f"✓ Retrieved {len(self.tools)} tools")
            return self.tools
        except Exception as e:
            logger.error(f"✗ Failed to list tools: {e}")
            raise

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
        """Call a specific tool on the server"""
        try:
            if arguments is None:
                arguments = {}

            response = await self.transport.send_request(
                "tools/call",
                {
                    "name": tool_name,
                    "arguments": arguments
                }
            )
            logger.info(f"✓ Tool '{tool_name}' executed successfully")
            return response
        except Exception as e:
            logger.error(f"✗ Failed to call tool '{tool_name}': {e}")
            raise

    async def list_resources(self) -> List[ResourceDefinition]:
        """List all available resources from the server"""
        try:
            response = await self.transport.send_request("resources/list")
            self.resources = [
                ResourceDefinition(
                    uri=resource["uri"],
                    name=resource.get("name", ""),
                    description=resource.get("description", ""),
                    mimeType=resource.get("mimeType", "")
                )
                for resource in response.get("resources", [])
            ]
            logger.info(f"✓ Retrieved {len(self.resources)} resources")
            return self.resources
        except Exception as e:
            logger.error(f"✗ Failed to list resources: {e}")
            raise

    async def read_resource(self, resource_uri: str) -> str:
        """Read the contents of a specific resource"""
        try:
            response = await self.transport.send_request(
                "resources/read",
                {"uri": resource_uri}
            )
            contents = response.get("contents", "")
            logger.info(f"✓ Resource '{resource_uri}' read successfully")
            return contents
        except Exception as e:
            logger.error(f"✗ Failed to read resource '{resource_uri}': {e}")
            raise

    async def list_prompts(self) -> List[PromptDefinition]:
        """List all available prompts from the server"""
        try:
            response = await self.transport.send_request("prompts/list")
            self.prompts = [
                PromptDefinition(
                    name=prompt["name"],
                    description=prompt.get("description", ""),
                    arguments=prompt.get("arguments", [])
                )
                for prompt in response.get("prompts", [])
            ]
            logger.info(f"✓ Retrieved {len(self.prompts)} prompts")
            return self.prompts
        except Exception as e:
            logger.error(f"✗ Failed to list prompts: {e}")
            raise

    async def get_prompt(self, prompt_name: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
        """Get a specific prompt from the server"""
        try:
            if arguments is None:
                arguments = {}

            response = await self.transport.send_request(
                "prompts/get",
                {
                    "name": prompt_name,
                    "arguments": arguments
                }
            )
            logger.info(f"✓ Prompt '{prompt_name}' retrieved successfully")
            return response
        except Exception as e:
            logger.error(f"✗ Failed to get prompt '{prompt_name}': {e}")
            raise

    async def disconnect(self) -> None:
        """Disconnect from the MCP server"""
        try:
            if self.transport:
                await self.transport.disconnect()
            logger.info("✓ Disconnected from MCP server")
        except Exception as e:
            logger.error(f"✗ Failed to disconnect: {e}")
            raise

    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.disconnect()


# Example usage
async def main():
    """Example demonstrating MCP client usage"""
    
    # Configure the MCP server connection
    config = MCPServerConfig(
        command="python",
        args=["mcp_server.py"],  # Path to your MCP server
        transport_type=TransportType.STDIO
    )

    try:
        async with MCPClient(config) as client:
            # List and display tools
            print("\n📋 Available Tools:")
            tools = await client.list_tools()
            for tool in tools:
                print(f"  • {tool.name}: {tool.description}")
                print(f"    Input Schema: {json.dumps(tool.inputSchema, indent=2)}")

            # Call a tool if available
            if tools:
                first_tool = tools[0]
                print(f"\n🔧 Calling tool: {first_tool.name}")
                result = await client.call_tool(first_tool.name, {})
                print(f"  Result: {json.dumps(result, indent=2)}")

            # List and display resources
            print("\n📚 Available Resources:")
            resources = await client.list_resources()
            for resource in resources:
                print(f"  • {resource.uri}")
                print(f"    Name: {resource.name}")
                print(f"    Description: {resource.description}")

            # Read a resource if available
            if resources:
                first_resource = resources[0]
                print(f"\n📖 Reading resource: {first_resource.uri}")
                content = await client.read_resource(first_resource.uri)
                print(f"  Content: {content[:200]}...")

            # List and display prompts
            print("\n💬 Available Prompts:")
            prompts = await client.list_prompts()
            for prompt in prompts:
                print(f"  • {prompt.name}: {prompt.description}")

    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
