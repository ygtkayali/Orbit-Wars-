import json
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_trace.py <log.json> [output.txt]")
        sys.exit(1)
        
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    with open(input_file, 'r') as f:
        data = json.load(f)
        
    trace_text = ""
    for step in data:
        if not step:
            continue
        # Assuming the structure is an array of steps, where each step is an array of agent data
        for item in step:
            if isinstance(item, dict) and "stderr" in item and item["stderr"]:
                trace_text += item["stderr"]

    if output_file:
        with open(output_file, 'w') as f:
            f.write(trace_text)
        print(f"Trace extracted to {output_file}")
    else:
        print(trace_text, end="")

if __name__ == "__main__":
    main()
