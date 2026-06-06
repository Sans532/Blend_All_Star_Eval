# GenAI Interview Task Scripts

## Overview
This repository contains a GenAI take-home coding task.

The purpose of the task is to assess:
- Python coding ability
- understanding of GenAI pipelines
- understanding of evaluation approaches for GenAI systems
- code quality and structure
- critical thinking skills

The repository contains a working GenAI pipeline. Your task is to review the code and implement appropriate evaluation metrics where indicated.

### Recommended Python Version
Python 3.11+ is recommended.

## Setup Instructions
### 1. Create a virtual environment
It is recomended to work from a virtual environment to help setting up the environment needed to run the LLM pipelines.

Windows:
    python -m venv venv
    .\venv\Scripts\Activate.ps1

Mac/Linux:
    python3 -m venv venv
    source venv/bin/activate

## 2. Install dependencies
Install the required packages using:
    pip install -r requirements.txt

## 3. Create a Groq API key

This task uses the Groq API to access open-source LLMs.
- Create an account
    Go to:
    https://console.groq.com/
    Sign in or create an account.
- Create an API key
    Navigate to the API Keys section
    Create a new API key
    Copy the generated key
    The key will look something like: gsk_xxxxxxxxxxxxxxxxxxxxxxxxx

## 4. Set the API key in your environment
Windows:
    $env:GROQ_API_KEY="your_api_key_here"

Mac/Linux:
    export GROQ_API_KEY="your_api_key_here"

## 5. Run the python script
Read through, understand and then run the python script. 
Observe the outputs in both the terminal window or the generated results folder.

## 6. Implement evaluation metrics
Follow the instructions 