Switched to using jupyter to avoid re-training data on every run

I need to use an older version of python (3.1) torch (1.12), numpy (<2) torch (1.12) to mattch the tutorial's results. THose commands were

py install 3.10
py -3.10 -m venv $project_name
.\$project_name\Scripts\Activate 
pip install --force-reinstall -v "torch==1.12"
pip install "numpy<2" 
pip install torch
pip install matplotlib

Then set the vscode interpreter to use the generated stuff