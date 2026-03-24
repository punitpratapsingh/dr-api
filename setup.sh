#!/bin/bash

# Diabetic Retinopathy Screening System - Setup Script
# This script automates the complete installation and setup process

set -e  # Exit on error

echo "=================================================="
echo "DR Screening System - Automated Setup"
echo "=================================================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check Python version
print_info "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    print_error "Python 3.10 or higher required. Found: $python_version"
    exit 1
fi
print_info "Python version OK: $python_version"

# Check if virtual environment exists
if [ -d "venv" ]; then
    print_warning "Virtual environment already exists"
    read -p "Do you want to recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Removing existing virtual environment..."
        rm -rf venv
    fi
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    print_info "Creating virtual environment..."
    python3 -m venv venv
    print_info "Virtual environment created"
fi

# Activate virtual environment
print_info "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
print_info "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1

# Install requirements
print_info "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt

print_info "Dependencies installed successfully"

# Create directories
print_info "Creating project directories..."
mkdir -p data/train data/test
mkdir -p models
mkdir -p uploads
mkdir -p outputs
mkdir -p logs
print_info "Directories created"

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    print_info "Creating .env file from template..."
    cp .env.example .env
    
    # Generate random secret key
    SECRET_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
    
    # Update .env file with generated secret key
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        sed -i '' "s/change-this-to-a-random-secret-key-in-production/$SECRET_KEY/" .env
    else
        # Linux
        sed -i "s/change-this-to-a-random-secret-key-in-production/$SECRET_KEY/" .env
    fi
    
    print_info ".env file created with random SECRET_KEY"
    print_warning "Please edit .env file to configure your dataset paths"
else
    print_warning ".env file already exists, skipping creation"
fi

# Check for CUDA
print_info "Checking for CUDA availability..."
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())" || true

# Display next steps
echo ""
echo "=================================================="
echo -e "${GREEN}Setup Complete!${NC}"
echo "=================================================="
echo ""
echo "Next Steps:"
echo ""
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Configure your settings:"
echo "   nano .env"
echo ""
echo "3. Prepare your dataset:"
echo "   - Place images in data/train/"
echo "   - Create trainLabels.csv"
echo ""
echo "4. Start the API server:"
echo "   python -m uvicorn main:app --reload"
echo ""
echo "5. Or start training:"
echo "   python train.py --data_dir ./data --image_dir ./data/train"
echo ""
echo "6. Access the API documentation:"
echo "   http://localhost:8000/docs"
echo ""
echo "=================================================="
echo ""

# Ask if user wants to download sample data
read -p "Would you like instructions for downloading the EyePACS dataset? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "EyePACS Dataset Download Instructions:"
    echo "======================================"
    echo ""
    echo "1. Visit: https://www.kaggle.com/c/diabetic-retinopathy-detection/data"
    echo "2. Accept the competition rules"
    echo "3. Download the following files:"
    echo "   - train.zip (contains training images)"
    echo "   - trainLabels.csv (training labels)"
    echo "   - test.zip (optional, for testing)"
    echo ""
    echo "4. Extract files:"
    echo "   unzip train.zip -d data/train/"
    echo "   mv trainLabels.csv data/"
    echo ""
    echo "5. Verify dataset structure:"
    echo "   data/"
    echo "   ├── train/"
    echo "   │   ├── 10_left.jpeg"
    echo "   │   ├── 10_right.jpeg"
    echo "   │   └── ..."
    echo "   └── trainLabels.csv"
    echo ""
fi

print_info "Setup script completed successfully!"
