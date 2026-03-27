import csv
import sys
import os

def load_submission(file_path):
 
    data = {}
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return None
        
    with open(file_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row['id']] = row['answer']
    return data

def compare(baseline_path, new_path):
    baseline = load_submission(baseline_path)
    new_result = load_submission(new_path)
    
    if baseline is None or new_result is None:
        return

    mismatches = []
    
    # Compare common IDs
    all_ids = sorted(set(baseline.keys()) | set(new_result.keys()), key=int)
    
    print(f"{'ID':>4} | {'Baseline':>10} | {'New Result':>10} | {'Status'}")
    print("-" * 45)
    
    match_count = 0
    total_count = 0
    
    for qid in all_ids:
        b_ans = baseline.get(qid, "Missing")
        n_ans = new_result.get(qid, "Missing")
        
        total_count += 1
        if b_ans == n_ans:
            match_count += 1
            # status = "✅ Match"
        else:
            mismatches.append(qid)
            status = "❌ MISMATCH"
            print(f"{qid:>4} | {b_ans:>10} | {n_ans:>10} | {status}")
            
    print("-" * 45)
    print(f"Summary:")
    print(f"  Total IDs checked: {total_count}")
    print(f"  Matches:           {match_count}")
    print(f"  Mismatches:        {len(mismatches)}")
    print(f"  Similarity:        {(match_count/total_count)*100:.2f}%" if total_count > 0 else "N/A")

if __name__ == "__main__":
    baseline_file = "/Users/mister1st/Downloads/answers.csv"
    
    if len(sys.argv) < 2:
        new_file = "/Users/mister1st/Documents/SA6/sa6h3/submission.csv"
    else:
        new_file = sys.argv[1]
        
    compare(baseline_file, new_file)
