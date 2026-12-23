from langchain.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """multiply two integers and return the result"""
    return a * b