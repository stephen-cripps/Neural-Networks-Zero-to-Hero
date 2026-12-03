$projectName = Split-Path -Path (Get-Location) -Leaf

py install 3.10
py -3.10 -m venv $ProjectName

$python = ".\$ProjectName\Scripts\python.exe"
& $python -m pip install "torch==1.12" "numpy<2" matplotlib notebook ipykernel
& $python -m ipykernel install --user --name $ProjectName --display-name $ProjectName

$notebook = @{
    cells = @(
        @{ cell_type = "code"; execution_count = $null; metadata = @{}; outputs = @(); source = @("import torch", "import torch.nn.functional as F", "import matplotlib.pyplot as plt", "%matplotlib inline" ) }
    )
    metadata = @{ kernelspec = @{ display_name = $ProjectName; language = "python"; name = $ProjectName } }
    nbformat = 4
    nbformat_minor = 5
} | ConvertTo-Json -Depth 10

Set-Content "$ProjectName.ipynb" $notebook -Encoding utf8
