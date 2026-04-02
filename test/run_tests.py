#!/usr/bin/env python3
"""
Test Suite Runner
Runs all unit tests and generates a comprehensive report.
"""

import sys
import os
import subprocess
import json
import time
from datetime import datetime
from pathlib import Path


class TestRunner:
    """Orchestrates test execution and reporting."""
    
    def __init__(self, test_dir=None):
        """Initialize test runner."""
        self.test_dir = test_dir or Path(__file__).parent
        self.results = {}
        self.start_time = None
        self.end_time = None
    
    def discover_tests(self):
        """Find all test files."""
        test_files = list(self.test_dir.glob('test_*.py'))
        return sorted(test_files)
    
    def run_test_file(self, test_file):
        """Run a single test file."""
        print(f"\n{'='*80}")
        print(f"Running: {test_file.name}")
        print(f"{'='*80}")
        
        start = time.time()
        try:
            result = subprocess.run(
                [sys.executable, str(test_file)],
                capture_output=True,
                text=True,
                timeout=300
            )
            elapsed = time.time() - start
            
            success = result.returncode == 0
            
            # Count passed/failed from output
            output = result.stdout + result.stderr
            passed = output.count(' PASSED') if success else 0
            failed = output.count(' FAILED')
            
            return {
                'file': test_file.name,
                'success': success,
                'elapsed': elapsed,
                'passed': passed,
                'failed': failed,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'returncode': result.returncode
            }
        except subprocess.TimeoutExpired:
            return {
                'file': test_file.name,
                'success': False,
                'elapsed': 300,
                'passed': 0,
                'failed': -1,
                'stdout': '',
                'stderr': 'Test timed out after 300 seconds',
                'returncode': -1
            }
        except Exception as e:
            return {
                'file': test_file.name,
                'success': False,
                'elapsed': 0,
                'passed': 0,
                'failed': -1,
                'stdout': '',
                'stderr': str(e),
                'returncode': -1
            }
    
    def run_all_tests(self):
        """Run all discovered tests."""
        print("\n" + "="*80)
        print("TEST SUITE RUNNER - Gauge Diffusion")
        print("="*80)
        
        test_files = self.discover_tests()
        print(f"\nDiscovered {len(test_files)} test files")
        
        if not test_files:
            print("⚠️  No test files found!")
            return False
        
        self.start_time = time.time()
        
        for test_file in test_files:
            result = self.run_test_file(test_file)
            self.results[test_file.name] = result
        
        self.end_time = time.time()
        return True
    
    def print_summary(self):
        """Print test execution summary."""
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        
        total_files = len(self.results)
        successful_files = sum(1 for r in self.results.values() if r['success'])
        failed_files = total_files - successful_files
        
        total_time = self.end_time - self.start_time if self.start_time else 0
        
        print(f"\nExecution Time: {total_time:.2f} seconds")
        print(f"Test Files: {total_files}")
        print(f"  ✅ Passed: {successful_files}")
        print(f"  ❌ Failed: {failed_files}")
        
        print("\n" + "-"*80)
        print("Results by File:")
        print("-"*80)
        
        for filename, result in self.results.items():
            status = "✅ PASS" if result['success'] else "❌ FAIL"
            elapsed = result['elapsed']
            returncode = result['returncode']
            print(f"{status} {filename:40s} ({elapsed:6.2f}s, rc={returncode})")
        
        # Print detailed failures
        failures = {k: v for k, v in self.results.items() if not v['success']}
        if failures:
            print("\n" + "="*80)
            print("FAILURE DETAILS")
            print("="*80)
            
            for filename, result in failures.items():
                print(f"\n{filename}:")
                print("-"*80)
                if result['stderr']:
                    print("STDERR:")
                    print(result['stderr'][:500])
                if result['stdout']:
                    print("STDOUT:")
                    print(result['stdout'][:500])
        
        return failed_files == 0
    
    def save_report(self, output_file='test_report.json'):
        """Save test report to JSON."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_files': len(self.results),
            'successful_files': sum(1 for r in self.results.values() if r['success']),
            'failed_files': sum(1 for r in self.results.values() if not r['success']),
            'total_time': self.end_time - self.start_time if self.start_time else 0,
            'results': {
                k: {
                    'success': v['success'],
                    'elapsed': v['elapsed'],
                    'passed': v['passed'],
                    'failed': v['failed'],
                    'returncode': v['returncode']
                }
                for k, v in self.results.items()
            }
        }
        
        output_path = self.test_dir / output_file
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✓ Report saved: {output_path}")
        return report


def main():
    """Main entry point."""
    runner = TestRunner()
    success = runner.run_all_tests()
    passed = runner.print_summary()
    report = runner.save_report()
    
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
