"""
scripts/test_ollama_connect.py
-------------------------------
Diagnostic script to verify that the LLM factory can successfully
connect to the local Ollama endpoint and get a response.
"""

import os
import sys
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.llm_factory import get_llm

def test_connectivity():
    load_dotenv()
    print(f"--- LLM Connectivity Test ---")
    print(f"Provider: {os.getenv('LLM_PROVIDER')}")
    print(f"Model:    {os.getenv('LLM_MODEL')}")
    print(f"Base URL: {os.getenv('LLM_BASE_URL')}")
    print(f"-----------------------------")
    
    try:
        llm = get_llm(temperature=0.0)
        print("Model instance created. Sending prompt...")
        response = llm.invoke("Say 'System Online' and nothing else.")
        print(f"Response: {response.content.strip()}")
        
        if "System Online" in response.content:
            print("\n✅ SUCCESS: Local LLM is responding correctly.")
        else:
            print("\n⚠️ WARNING: Response received but didn't match expected output.")
            print(f"Full response: {response.content}")
            
    except Exception as e:
        print(f"\n❌ FAILED: Could not connect to Ollama.")
        print(f"Error: {e}")
        print("\nPossible fixes:")
        print("1. Ensure Ollama is running (`ollama serve`).")
        print(f"2. Ensure the model '{os.getenv('LLM_MODEL')}' is installed (`ollama pull {os.getenv('LLM_MODEL')}`).")

if __name__ == "__main__":
    test_connectivity()
