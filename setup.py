#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script setup để cài đặt và kiểm tra pipeline
"""

import subprocess
import sys
import os

def run_command(command, description=""):
    """Chạy command với error handling"""
    print(f"🔧 {description}")
    print(f"   Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"   ✅ Success")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Error: {e}")
        if e.stdout:
            print(f"   Output: {e.stdout}")
        if e.stderr:
            print(f"   Error: {e.stderr}")
        return False

def check_python_version():
    """Kiểm tra Python version"""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python version OK")
        return True
    else:
        print("❌ Python 3.8+ required")
        return False

def install_dependencies():
    """Cài đặt dependencies"""
    print("\n📦 Installing dependencies...")
    
    # Update pip
    if not run_command("python -m pip install --upgrade pip", "Updating pip"):
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    # Install CLIP specifically
    if not run_command("pip install git+https://github.com/openai/CLIP.git", "Installing CLIP"):
        print("⚠️ CLIP installation failed, trying alternative...")
        if not run_command("pip install clip-by-openai", "Installing CLIP alternative"):
            return False
    
    return True

def check_files():
    """Kiểm tra các file cần thiết"""
    print("\n📁 Checking required files...")
    
    required_files = [
        "config.py",
        "embedder.py", 
        "qdrant_utils.py",
        "postgres_utils.py",
        "object_reranking.py",
        "search_single.py",
        "search_chain.py",
        "main.py",
        "objects_vi.json",
        "requirements.txt"
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} - MISSING")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n❌ Missing files: {missing_files}")
        return False
    
    print("✅ All required files present")
    return True

def check_data_structure():
    """Kiểm tra cấu trúc dữ liệu"""
    print("\n💾 Checking data structure...")
    
    data_root = r"D:\data"
    
    if not os.path.exists(data_root):
        print(f"❌ Data root not found: {data_root}")
        return False
    
    print(f"✅ Data root found: {data_root}")
    
    # Check key directories
    expected_dirs = [
        "clip-features-32-aic25-b1",
        "map-keyframes-aic25-b1", 
        "objects-aic25-b1",
        "media-info-aic25-b1"
    ]
    
    for dir_name in expected_dirs:
        dir_path = os.path.join(data_root, dir_name)
        if os.path.exists(dir_path):
            print(f"   ✅ {dir_name}")
        else:
            print(f"   ⚠️ {dir_name} - NOT FOUND")
    
    return True

def setup_virtual_env():
    """Hướng dẫn setup virtual environment"""
    print("\n🏠 Virtual Environment Setup")
    
    venv_path = r".\venv_qdrant"
    
    if os.path.exists(venv_path):
        print(f"✅ Virtual environment found: {venv_path}")
        print("💡 To activate:")
        print(f"   .\\venv_qdrant\\Scripts\\activate")
        return True
    else:
        print(f"⚠️ Virtual environment not found: {venv_path}")
        print("💡 To create:")
        print("   python -m venv venv_qdrant")
        print("   .\\venv_qdrant\\Scripts\\activate")
        print("   pip install -r requirements.txt")
        return False

def test_basic_imports():
    """Test import cơ bản"""
    print("\n🧪 Testing basic imports...")
    
    test_imports = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"), 
        ("psycopg2", "PostgreSQL driver"),
        ("qdrant_client", "Qdrant client"),
        ("torch", "PyTorch"),
        ("clip", "CLIP")
    ]
    
    all_passed = True
    
    for module, description in test_imports:
        try:
            __import__(module)
            print(f"   ✅ {description}")
        except ImportError as e:
            print(f"   ❌ {description} - {e}")
            all_passed = False
    
    return all_passed

def main():
    """Main setup function"""
    print("🚀 Pipeline Setup Script")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check files
    if not check_files():
        return False
    
    # Check virtual environment
    setup_virtual_env()
    
    # Check data structure
    check_data_structure()
    
    # Ask user if they want to install dependencies
    if len(sys.argv) > 1 and "--install" in sys.argv:
        if not install_dependencies():
            return False
        
        if not test_basic_imports():
            print("⚠️ Some imports failed after installation")
    else:
        print("\n💡 To install dependencies, run:")
        print("   python setup.py --install")
        
        # Test imports anyway
        test_basic_imports()
    
    print("\n" + "=" * 50)
    print("📋 Next Steps:")
    print("1. Ensure Qdrant is running: docker run -p 6333:6333 qdrant/qdrant")
    print("2. Ensure PostgreSQL is running with kis_db database")
    print("3. Run test: python test_pipeline.py")
    print("4. Run pipeline: python main.py")
    
    print("\n✅ Setup completed!")
    return True

if __name__ == "__main__":
    main()
