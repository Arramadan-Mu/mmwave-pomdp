# check_setup.py
# Project structure and setup validation script

import os
import sys
import importlib.util
from pathlib import Path

def check_file_exists(filepath, description):
    """Check if a file exists and report status"""
    if os.path.exists(filepath):
        print(f"✅ {description}: {filepath}")
        return True
    else:
        print(f"❌ MISSING {description}: {filepath}")
        return False

def check_directory_exists(dirpath, description):
    """Check if a directory exists and report status"""
    if os.path.isdir(dirpath):
        print(f"✅ {description}: {dirpath}/")
        return True
    else:
        print(f"❌ MISSING {description}: {dirpath}/")
        return False

def check_python_import(module_name, description):
    """Check if a Python module can be imported"""
    try:
        importlib.import_module(module_name)
        print(f"✅ {description}")
        return True
    except ImportError as e:
        print(f"❌ IMPORT ERROR {description}: {e}")
        return False

def main():
    print("=== mmWave POMDP Project Setup Checker ===\n")
    
    # Get project root
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    print(f"Project root: {project_root.absolute()}\n")
    
    all_checks_passed = True
    
    # 1. Check core project files
    print("📁 Core Project Files:")
    core_files = [
        ("main.py", "Main runner script"),
        ("requirements.txt", "Dependencies file"),
        ("README.md", "Project documentation")
    ]
    
    for filepath, description in core_files:
        if not check_file_exists(filepath, description):
            all_checks_passed = False
    
    print()
    
    # 2. Check package directories
    print("📦 Package Directories:")
    packages = [
        ("environments", "Environments package"),
        ("channel", "Channel models package"), 
        ("models", "POMDP models package"),
        ("training", "Training package"),
        ("evaluation", "Evaluation package"),
        ("utils", "Utilities package")
    ]
    
    for dirpath, description in packages:
        if not check_directory_exists(dirpath, description):
            all_checks_passed = False
    
    print()
    
    # 3. Check __init__.py files
    print("🔧 Package Initialization Files:")
    init_files = [
        ("environments/__init__.py", "Environments __init__.py"),
        ("channel/__init__.py", "Channel __init__.py"),
        ("models/__init__.py", "Models __init__.py"),
        ("training/__init__.py", "Training __init__.py"),
        ("evaluation/__init__.py", "Evaluation __init__.py"),
        ("utils/__init__.py", "Utils __init__.py")
    ]
    
    for filepath, description in init_files:
        if not check_file_exists(filepath, description):
            all_checks_passed = False
    
    print()
    
    # 4. Check core implementation files
    print("🧠 Core Implementation Files:")
    implementation_files = [
        ("environments/simple_mmwave_env.py", "Simple mmWave Environment"),
        ("channel/statistical_channel.py", "Statistical Channel Model"),
        ("models/pomdp_formulation.py", "POMDP Formulation"),
        ("training/train_simple_ppo.py", "PPO Training Pipeline"),
        ("evaluation/simple_evaluation.py", "Evaluation Suite")
    ]
    
    for filepath, description in implementation_files:
        if not check_file_exists(filepath, description):
            all_checks_passed = False
    
    print()
    
    # 5. Check Python dependencies (basic ones)
    print("🐍 Critical Python Dependencies:")
    critical_imports = [
        ("torch", "PyTorch"),
        ("numpy", "NumPy"),
        ("gymnasium", "Gymnasium"),
        ("stable_baselines3", "Stable-Baselines3"),
        ("matplotlib", "Matplotlib")
    ]
    
    for module_name, description in critical_imports:
        if not check_python_import(module_name, description):
            all_checks_passed = False
    
    print()
    
    # 6. Check GPU setup (informational)
    print("🚀 GPU Setup (informational):")
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.version.cuda}")
            print(f"✅ GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                print(f"✅ GPU {i}: {gpu_name}")
        else:
            print("⚠️  CUDA not available - will use CPU (slower)")
            
    except ImportError:
        print("❌ Cannot check GPU setup - PyTorch not installed")
        all_checks_passed = False
    
    print()
    
    # 7. Final status
    print("=" * 50)
    if all_checks_passed:
        print("🎉 ALL CHECKS PASSED!")
        print("\nYour project is properly set up. You can now:")
        print("1. Run basic tests: python main.py test")
        print("2. Run training test: python main.py test --quick-train")
        print("3. Start full training: python main.py train")
        print("\nRefer to README.md for detailed usage instructions.")
    else:
        print("❌ SOME CHECKS FAILED!")
        print("\nPlease fix the missing files/dependencies above.")
        print("Make sure all scripts are in the correct locations.")
        print("Install missing dependencies with: pip install -r requirements.txt")
    
    print("=" * 50)
    
    return all_checks_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)