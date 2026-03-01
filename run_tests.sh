#!/bin/bash
# Test runner script for running gait analysis tests

set -e  # Exit on error

echo "========================================"
echo "Running Gait Analysis Test Suite"
echo "========================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if pytest is installed
if ! command -v pytest &> /dev/null; then
    echo -e "${RED}Error: pytest is not installed${NC}"
    echo "Install it with: pip install pytest pytest-cov"
    exit 1
fi

# Parse command line arguments
TEST_PATH="tests"
VERBOSE=""
COVERAGE="--cov=asdrp --cov-report=html --cov-report=term-missing"
MARKERS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -v|--verbose)
            VERBOSE="-v"
            shift
            ;;
        -vv|--very-verbose)
            VERBOSE="-vv"
            shift
            ;;
        -s|--show-output)
            VERBOSE="$VERBOSE -s"
            shift
            ;;
        --no-cov|--no-coverage)
            COVERAGE=""
            shift
            ;;
        -m|--marker)
            MARKERS="-m $2"
            shift 2
            ;;
        -k|--keyword)
            MARKERS="-k $2"
            shift 2
            ;;
        --unit)
            TEST_PATH="tests/test_pose tests/test_video tests/test_analysis tests/test_visualization"
            shift
            ;;
        --integration)
            TEST_PATH="tests/test_pipeline.py"
            shift
            ;;
        --fast)
            MARKERS="-m 'not slow'"
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_tests.sh [OPTIONS] [PATH]"
            echo ""
            echo "Options:"
            echo "  -v, --verbose           Verbose output"
            echo "  -vv, --very-verbose     Very verbose output"
            echo "  -s, --show-output       Show print statements"
            echo "  --no-cov                Skip coverage report"
            echo "  -m, --marker MARKER     Run tests with specific marker"
            echo "  -k, --keyword KEYWORD   Run tests matching keyword"
            echo "  --unit                  Run only unit tests"
            echo "  --integration           Run only integration tests"
            echo "  --fast                  Skip slow tests"
            echo "  -h, --help              Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./run_tests.sh                          # Run all tests"
            echo "  ./run_tests.sh -v                       # Verbose output"
            echo "  ./run_tests.sh --unit                   # Run unit tests only"
            echo "  ./run_tests.sh -k test_init             # Run tests matching 'test_init'"
            echo "  ./run_tests.sh tests/test_pose          # Run pose tests only"
            echo "  ./run_tests.sh --fast                   # Skip slow tests"
            exit 0
            ;;
        *)
            TEST_PATH="$1"
            shift
            ;;
    esac
done

# Run tests
echo -e "${YELLOW}Running tests...${NC}"
echo "Path: $TEST_PATH"
echo "Options: $VERBOSE $COVERAGE $MARKERS"
echo ""

if pytest $VERBOSE $COVERAGE $MARKERS $TEST_PATH; then
    echo ""
    echo -e "${GREEN}✓ All tests passed!${NC}"

    if [[ ! -z "$COVERAGE" ]]; then
        echo ""
        echo -e "${YELLOW}Coverage report generated at: htmlcov/index.html${NC}"
        echo "Open it with: open htmlcov/index.html (macOS) or xdg-open htmlcov/index.html (Linux)"
    fi

    exit 0
else
    echo ""
    echo -e "${RED}✗ Some tests failed${NC}"
    exit 1
fi
