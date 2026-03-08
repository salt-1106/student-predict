# StudentPredict 项目安装与使用说明
### 一、项目概述
该项目围绕学生成绩数据（`student-mat.csv`、`student-por.csv`）展开数据分析，包含数据处理、可视化（如直方图、箱线图、ROC曲线等）及相关分析脚本，可用于探索学生特征与成绩之间的关联规律。

## 二、安装步骤
### 1. 环境要求
Python 3.7+
依赖库：pandas、numpy、matplotlib、scikit-learn、seaborn（根据脚本功能推测核心依赖）

### 2. 克隆/下载项目
将项目文件完整下载到本地，确保目录结构如下：
```
student-predict/
├── rilitu.png
├── sandian.png
├── svm_roc_curve.png
├── system_analysis_report.txt
├── xiangxian.png
├── zhifang.png
└── StudentPredictProject/
    ├── __pycache__/
    ├── static/
    ├── student-mat.csv
    ├── student-por.csv
    ├── student_data_analysis.py
    ├── system_analysis_report.txt
    ├── templates/
    └── test_student_data_analysis.py
```

### 3. 安装依赖包
打开终端/命令行，进入项目根目录（`student-predict`），执行以下命令安装依赖：
pip install pandas numpy matplotlib scikit-learn seaborn


## 三、使用说明
### 1. 核心脚本运行
#### （1）学生数据分析主脚本
运行`student_data_analysis.py`可执行核心数据分析逻辑（如数据清洗、可视化、建模等）：
cd StudentPredictProject
python student_data_analysis.py

脚本功能：读取student-mat.csv（数学成绩）和student-por.csv（葡萄牙语成绩）数据，完成数据探索、可视化（生成直方图、箱线图、散点图、ROC曲线等），并输出分析报告到`system_analysis_report.txt`。
输出文件：运行后会生成/更新各类可视化图片（如`zhifang.png`、`xiangxian.png`、`svm_roc_curve.png`等）和分析报告。

#### （2）测试脚本运行
运行`test_student_data_analysis.py`验证核心分析逻辑的正确性：
cd StudentPredictProject
python test_student_data_analysis.py

脚本功能：对主分析脚本的关键函数/逻辑进行单元测试，确保数据处理、计算逻辑无错误。

### 2. 结果查看
**可视化图片**：项目根目录下的`rilitu.png`（热力图）、`sandian.png`（散点图）、`svm_roc_curve.png`（SVM模型ROC曲线）、`xiangxian.png`（箱线图）、`zhifang.png`（直方图）为数据分析生成的可视化结果，可直接打开查看。
**分析报告**：`student-predict/system_analysis_report.txt`和`StudentPredictProject/system_analysis_report.txt`为数据分析的文本报告，包含数据统计、特征分析、模型评估等内容，可使用文本编辑器打开查看。

