import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, roc_curve, auc
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from functools import reduce
import warnings

# 设置中文字体为黑体，解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
# 设置负号正常显示
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings("ignore")


def read_data():
    """
    读取两份学生数据文件（数学和葡萄牙语相关）
    :return: 包含数学数据和葡萄牙语数据的两个DataFrame对象
    """
    data_mat = pd.read_csv("D:\DataProcessing\pycharmprojects\StudentPredictProject(1)\StudentPredictProject\student-mat.csv", sep=';')
    data_por = pd.read_csv("D:\DataProcessing\pycharmprojects\StudentPredictProject(1)\StudentPredictProject\student-por.csv", sep=';')
    return data_mat, data_por


def preprocess_data(data):
    """
    对输入的数据进行全面预处理，包括检查缺失值、处理异常值、去除重复数据、变量编码等操作
    :param data: 输入的DataFrame数据（可以是数学或者葡萄牙语相关数据）
    :return: 预处理后的数据DataFrame
    """
    # 检查缺失值
    print("缺失值统计")
    print(data.isnull().sum())

    # 处理异常值（采用四分位距法处理数值型列的异常值）
    def handle_outliers(df):
        """
        使用四分位距法处理数值型列的异常值，将超出上下限的值替换为边界值
        """
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = np.where((df[col] < lower_bound), lower_bound, df[col])
            df[col] = np.where((df[col] > upper_bound), upper_bound, df[col])
        return df

    data = handle_outliers(data)
    print("异常值统计")
    print(data)
    # 去除重复数据
    data = data.drop_duplicates()

    # 将类别变量转换为数值型变量
    data['school'] = data['school'].replace({'GP': 1, 'MS': 0})
    data['sex'] = data['sex'].replace({'M': 1, 'F': 0})
    data['address'] = data['address'].replace({'U': 1, 'R': 0})
    data['famsize'] = data['famsize'].replace({'GT3': 1, 'LE3': 0})
    data['Pstatus'] = data['Pstatus'].replace({'T': 1, 'A': 0})
    data['Mjob'] = data['Mjob'].replace({'at_home': 0, 'health': 1,'services': 2, 'teacher': 3, 'other': 4})
    data['Fjob'] = data['Fjob'].replace({'at_home': 0, 'health': 1,'services': 2, 'teacher': 3, 'other': 4})
    data['reason'] = data['reason'].replace({'home': 0, 'course': 1,'reputation': 2, 'other': 3})
    data['guardian'] = data['guardian'].replace({'mother': 0, 'father': 1, 'other': 2})
    feature = ['schoolsup','famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
    data[feature] = data[feature].replace({'no': 0, 'yes': 1})

    # 特征提取与构建 - 变量编码
    categorical_cols = data.select_dtypes(include=['object']).columns
    data = encode_categorical_columns(data, categorical_cols)

    # 去除'Unnamed: 0'列（如果存在）
    if 'Unnamed: 0' in data.columns:
        data = data.drop(['Unnamed: 0'], axis=1)

    return data


def encode_categorical_columns(df, cols):
    """
    使用LabelEncoder对指定的类别型列进行编码，将字符串类型的类别转换为数值型
    """
    le = LabelEncoder()
    for col in cols:
        encoded_col = le.fit_transform(df[col])
        df[col] = encoded_col.astype(np.int64)
    return df


def prepare_data_subset(df, subset_condition=None):
    """
    根据给定条件从数据集中提取符合需求的数据子集，若未提供条件则返回原数据集
    参数：
    - df: 原始数据集（DataFrame类型）
    - subset_condition: 提取子集的条件（可以是布尔索引、函数等，可为None）
    返回：
    - subset_df: 提取后的子集数据（DataFrame类型）
    """
    if subset_condition is None:
        subset_df = df
    elif isinstance(subset_condition, pd.Series) or isinstance(subset_condition, np.ndarray):
        subset_df = df[subset_condition]
    elif callable(subset_condition):
        subset_df = df[subset_condition(df)]
    else:
        raise ValueError("不支持的条件类型，请提供布尔索引、可调用函数或None作为条件。")
    return subset_df


def regression_analysis(data):
    """
    对输入的数据进行回归分析，使用线性回归模型，并评估模型性能
    :param data: 包含特征和目标变量的DataFrame数据
    :return: 包含MAE、RMSE、R2值的字典，用于后续报告生成
    """
    X = data.drop(['G3'], axis=1)
    y = data['G3']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print (f"平均绝对误差（MAE）：{mae}")
    print (f"均方根误差（RMSE）：{rmse}")
    print (f"决定系数（R²）：{r2}")
    return {'mae': mae, 'rmse': rmse, 'r2': r2}


def classification_analysis(data):
    """
    对输入的数据进行分类分析，使用几种常见的分类模型进行训练、预测和性能评估，并绘制SVM模型的ROC曲线
    :param data: 包含特征和目标变量的DataFrame数据
    :return: 包含各分类器性能指标的字典，用于后续报告生成
    """
    y_class = (data['G3'] >= 10).astype(int)
    X_class = data.drop(['G3'], axis=1)
    X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(X_class, y_class, test_size=0.2,random_state=42)
    classifiers = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=42)
    }
    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train_class, y_train_class)
        y_pred_class = clf.predict(X_test_class)
        accuracy = accuracy_score(y_test_class, y_pred_class)
        f1 = f1_score(y_test_class, y_pred_class)
        confusion = confusion_matrix(y_test_class, y_pred_class)
        results[name] = {
            'accuracy': accuracy,
            'f1': f1,
            'confusion_matrix': confusion,
            'classification_report': classification_report(y_test_class, y_pred_class)
        }
        if name == "SVM":
            y_score = clf.decision_function(X_test_class)
            fpr, tpr, thresholds = roc_curve(y_test_class, y_score)
            roc_auc = auc(fpr, tpr)
            results[name]['roc_auc'] = roc_auc

            # 绘制SVM的ROC曲线
            plt.plot(fpr, tpr, label=f'SVM (AUC = {roc_auc:.2f})')
            plt.xlabel('假正率 (False Positive Rate)')
            plt.ylabel('真正率 (True Positive Rate)')
            plt.title('SVM分类器的ROC曲线')
            plt.legend(loc='lower right')
            plt.savefig('svm_roc_curve.png')  # 保存ROC曲线图片
            plt.show()

    return results


def clustering_analysis(data):
    """
    对输入的数据进行聚类分析，使用K-Means和层次聚类算法，计算轮廓系数并展示K-Means聚类结果
    :param data: 包含特征的DataFrame数据
    :return: 包含各聚类算法轮廓系数的字典，用于后续报告生成
    """
    X = data.drop(['G3'], axis=1)
    # K-Means聚类
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)   #基于数据 X 进行聚类模型的训练
    labels_kmeans = kmeans.labels_    #获取到每个数据点所属的聚类标签
    #计算k-means轮廓系数
    silhouette_avg_kmeans = silhouette_score(X, labels_kmeans)
    print(f"K-Means聚类轮廓系数: {silhouette_avg_kmeans}")

    # 层次聚类
    hierarchical = AgglomerativeClustering(n_clusters=3, linkage='ward')  #连接方式ward
    labels_hierarchical = hierarchical.fit_predict(X)
    silhouette_avg_hierarchical = silhouette_score(X, labels_hierarchical)
    print(f"层次聚类轮廓系数: {silhouette_avg_hierarchical}")

    return {
        'kmeans': {'silhouette_avg': silhouette_avg_kmeans},
        'hierarchical': {'silhouette_avg': silhouette_avg_hierarchical}
    }


def visualization(data):
    """
    对输入的数据进行多种可视化展示，包括数据分布展示、相关性分析热力图以及多维数据交互式可视化
    :param data: 包含特征和目标变量的DataFrame数据
    :return: 无，直接展示相应的可视化图表
    """
    # 设置中文字体为黑体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    # 直方图
    plt.figure(figsize=(10, 6))  #设置画布大小
    sns.histplot(data['age'], bins=20, kde=True)
    plt.title('学生年龄分布')
    plt.savefig('zhifang.png')
    plt.show()
    # 箱线图
    plt.figure(figsize=(10, 6))
    sns.boxplot(data['G3'])
    plt.title('G3成绩分布')
    plt.savefig('xiangxian.png')
    plt.show()
    # 散点图
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='age', y='G3', data=data, hue='sex')
    plt.title('年龄与G3成绩关系')
    plt.savefig('sandian.png')
    plt.show()
    # 分析结果展示 - 热力图展示特征之间的相关性
    corr_matrix = data.corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.title('热力图展示')
    plt.savefig('rilitu.png')
    plt.show()
    # 关系展示 - 多维数据的交互式可视化（以Plotly绘制散点图矩阵为例，展示部分特征关系）
    fig = px.scatter_matrix(data, dimensions=['age', 'G3', 'traveltime','studytime'], color='sex')
    fig.show()


def generate_report(regression_results, classification_results, clustering_results, visualization_results):
    """
    生成系统分析报告及成果
    :param regression_results: 回归分析结果字典
    :param classification_results: 分类分析结果字典
    :param clustering_results: 聚类分析结果字典
    :param visualization_results: 可视化相关说明（此处暂未修改参数类型，可按需进一步细化）
    :return: 无，直接保存报告文件
    """
    report = f"""
    系统分析报告及成果

    回归分析结果：
    平均绝对误差 (MAE): {regression_results['mae']}
    均方根误差 (RMSE): {regression_results['rmse']}
    决定系数: {regression_results['r2']}

    分类分析结果：
    Decision Tree 分类器性能指标：
    准确率: {classification_results['Decision Tree']['accuracy']}
    F1分数: {classification_results['Decision Tree']['f1']}
    混淆矩阵: {classification_results['Decision Tree']['confusion_matrix']}

    KNN 分类器性能指标：
    准确率: {classification_results['KNN']['accuracy']}
    F1分数: {classification_results['KNN']['f1']}
    混淆矩阵: {classification_results['KNN']['confusion_matrix']}

    SVM 分类器性能指标：
    准确率: {classification_results['SVM']['accuracy']}
    F1分数: {classification_results['SVM']['f1']}
    混淆矩阵: {classification_results['SVM']['confusion_matrix']}
    SVM ROC曲线下面积: {classification_results['SVM']['roc_auc']}

    聚类分析结果：
    K-Means聚类轮廓系数: {clustering_results['kmeans']['silhouette_avg']}
    层次聚类轮廓系数: {clustering_results['hierarchical']['silhouette_avg']}

    可视化结果：
    {visualization_results}
    """

    with open('system_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("系统分析报告已生成并保存。")


def main():
    # 读取数据
    data_mat, data_por = read_data()
    # 预处理数学数据
    preprocessed_data_mat = preprocess_data(data_mat)

    # 示例1：提取年龄大于等于18岁的学生数据子集（使用布尔索引条件）
    subset_condition_1 = preprocessed_data_mat['age'] >= 18
    subset_data_1 = prepare_data_subset(preprocessed_data_mat, subset_condition_1)
    print("示例1：年龄大于等于18岁的学生数据子集：")
    print(subset_data_1.head())

    # 示例2：提取性别为女性（数值编码为0）的学生数据子集（使用布尔索引条件）
    subset_condition_2 = preprocessed_data_mat['sex'] == 0
    subset_data_2 = prepare_data_subset(preprocessed_data_mat, subset_condition_2)
    print("示例2：性别为女性的学生数据子集：")
    print(subset_data_2.head())

    # 示例3：定义函数提取成绩（G3列）高于平均成绩的学生数据子集（使用函数条件）
    def score_above_average(df):
        average_score = df['G3'].mean()
        return df['G3'] > average_score

    subset_data_3 = prepare_data_subset(preprocessed_data_mat, score_above_average)
    print("示例3：成绩高于平均成绩的学生数据子集：")
    print(subset_data_3.head())

    # 进行数学数据的回归分析，收集结果
    regression_results = regression_analysis(preprocessed_data_mat)
    # 进行数学数据的分类分析，收集结果
    classification_results = classification_analysis(preprocessed_data_mat)
    # 进行数学数据的聚类分析，收集结果
    clustering_results = clustering_analysis(preprocessed_data_mat)
    # 进行数学数据的可视化展示
    visualization(preprocessed_data_mat)
    # 生成报告
    generate_report(regression_results, classification_results, clustering_results, "已展示学生年龄分布、G3成绩分布、年龄与G3成绩关系、特征之间的相关性热力图以及多维数据交互式可视化。")


if __name__ == "__main__":
    main()

