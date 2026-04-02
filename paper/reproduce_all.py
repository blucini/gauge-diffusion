"""
Master Script: Reproduce All Figures and Tables

This script runs all paper reproduction scripts sequentially and generates
a comprehensive report of all results.
"""

import os
import sys
import subprocess
import time
from datetime import datetime
import json

SCRIPTS = [
    ('fig1_training_loss.py', 'Figure 1: Training Loss Curves'),
    ('fig2_comparison.py', 'Figure 2: MC vs Diffusion Comparison'),
    ('fig3_observables_wilson.py', 'Figure 3: Observables and Wilson Loops'),
    ('fig4_generalization.py', 'Figure 4: Generalization to Larger Lattices'),
    ('fig5_topology.py', 'Figure 5: Topological Susceptibility'),
    ('table1_metrics.py', 'Table 1: Acceptance Rates and Metrics'),
    ('table2_generalization.py', 'Table 2: Generalization Performance'),
]

def ensure_results_dir():
    """Ensure results directory exists."""
    os.makedirs('results', exist_ok=True)

def run_script(script_path, description):
    """Run a single reproduction script."""
    print(f"\n{'='*80}")
    print(f"Running: {description}")
    print(f"Script:  {script_path}")
    print(f"{'='*80}")
    
    start_time = time.time()
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            check=True
        )
        elapsed = time.time() - start_time
        return {
            'status': 'success',
            'elapsed': elapsed,
            'error': None
        }
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        return {
            'status': 'failed',
            'elapsed': elapsed,
            'error': str(e)
        }

def generate_report(results):
    """Generate a comprehensive summary report."""
    print("\n" + "="*80)
    print("REPRODUCTION SUMMARY REPORT")
    print("="*80)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nGenerated: {timestamp}")
    
    print("\nScript Results:")
    print("-"*80)
    
    total_time = 0
    successes = 0
    failures = 0
    
    for (script, desc), result in zip(SCRIPTS, results):
        status_symbol = "✓" if result['status'] == 'success' else "✗"
        status_str = result['status'].upper()
        elapsed = result['elapsed']
        total_time += elapsed
        
        if result['status'] == 'success':
            successes += 1
        else:
            failures += 1
        
        print(f"{status_symbol} {desc:50s} {elapsed:7.2f}s [{status_str}]")
    
    print("\n" + "-"*80)
    print(f"Total: {successes} successful, {failures} failed")
    print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print("-"*80)
    
    # Save report to file
    report = {
        'timestamp': timestamp,
        'results': [
            {
                'script': script,
                'description': desc,
                'status': result['status'],
                'elapsed_seconds': result['elapsed'],
                'error': result['error']
            }
            for (script, desc), result in zip(SCRIPTS, results)
        ],
        'summary': {
            'total_scripts': len(SCRIPTS),
            'successful': successes,
            'failed': failures,
            'total_time_seconds': total_time
        }
    }
    
    with open('results/reproduction_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n✓ Report saved: results/reproduction_report.json")
    
    # Print output files
    print("\nOutput Files:")
    print("-"*80)
    
    if os.path.exists('results'):
        files = sorted([f for f in os.listdir('results') if os.path.isfile(os.path.join('results', f))])
        for f in files:
            fpath = os.path.join('results', f)
            size = os.path.getsize(fpath)
            size_str = f"{size/1024:.1f} KB" if size > 1024 else f"{size} B"
            print(f"  • {f:40s} ({size_str})")
    
    print("\n" + "="*80)
    
    if failures == 0:
        print("✅ ALL REPRODUCTIONS SUCCESSFUL!")
    else:
        print(f"⚠️  {failures} reproduction(s) failed - see above for details")
    
    print("="*80)

def main():
    print("\n" + "="*80)
    print("GAUGE DIFFUSION - PAPER REPRODUCTION")
    print("Reproducing all figures and tables from arXiv:2601.19552")
    print("="*80)
    
    # Setup
    ensure_results_dir()
    
    # Run all scripts
    results = []
    for script, description in SCRIPTS:
        if not os.path.exists(script):
            print(f"\n⚠️  Script not found: {script}")
            results.append({
                'status': 'skipped',
                'elapsed': 0,
                'error': 'Script not found'
            })
            continue
        
        result = run_script(script, description)
        results.append(result)
    
    # Generate report
    generate_report(results)
    
    # Exit with appropriate code
    failures = sum(1 for r in results if r['status'] == 'failed')
    sys.exit(failures)

if __name__ == '__main__':
    main()
