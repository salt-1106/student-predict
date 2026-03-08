import unittest
import time
import os
import pandas as pd
import numpy as np
# 假设上述代码所在文件名为 student_data_analysis.py，根据实际情况调整导入方式
import student_data_analysis as sda


# 功能测试 - 单元测试类
class TestStudentDataAnalysis(unittest.TestCase):
    def setUp(self):
        # 读取测试数据，这里假设你有合适的小样本测试数据文件，可根据实际情况替换路径和文件名
        self.test_data_mat = pd.read_csv("test_student-mat.csv", sep=';')
        self.test_data_por = pd.read_csv("test_student-por.csv", sep=';')

    # 测试 read_data 函数是否能正确读取数据并返回两个 DataFrame 对象
    def test_read_data(self):
        data_mat, data_por = sda.read_data()
        self.assertEqual(isinstance(data_mat, pd.DataFrame), True, "读取的数学数据不是DataFrame类型")
        self.assertEqual(isinstance(data_por, pd.DataFrame), True, "读取的葡萄牙语数据不是DataFrame类型")

    # 测试 preprocess_data 函数对数据的预处理操作是否正确执行并返回预期的 DataFrame 类型
    def test_preprocess_data(self):
        processed_data = sda.preprocess_data(self.test_data_mat)
        self.assertEqual(isinstance(processed_data, pd.DataFrame), True, "预处理后的数据不是DataFrame类型")
        self.assertEqual(processed_data.isnull().sum().sum(), 0, "预处理后的数据仍存在缺失值")

    # 测试 encode_categorical_columns 函数对类别列编码是否正确，编码后是否为 DataFrame 且列类型符合预期
    def test_encode_categorical_columns(self):
        sample_df = pd.DataFrame({'col1': ['a', 'b', 'a'], 'col2': ['c', 'd', 'e']})
        cols_to_encode = ['col1']
        encoded_df = sda.encode_categorical_columns(sample_df, cols_to_encode)
        self.assertEqual(isinstance(encoded_df, pd.DataFrame), True, "编码后的数据不是DataFrame类型")
        self.assertEqual(encoded_df['col1'].dtype, np.int64, "编码后的列数据类型不是预期的整数类型")

    # 测试 prepare_data_subset 函数根据不同条件提取子集的功能是否正确
    def test_prepare_data_subset(self):
        sample_df = pd.DataFrame({'col1': [1, 2, 3], 'col2': [4, 5, 6]})
        subset_condition_1 = sample_df['col1'] > 1
        subset_df_1 = sda.prepare_data_subset(sample_df, subset_condition_1)
        self.assertEqual(isinstance(subset_df_1, pd.DataFrame), True, "提取的子集数据（条件1）不是DataFrame类型")
        self.assertEqual(len(subset_df_1), 2, "提取的子集数据（条件1）数量不符合预期")

        subset_condition_2 = lambda df: df['col2'] < 6
        subset_df_2 = sda.prepare_data_subset(sample_df, subset_condition_2)
        self.assertEqual(isinstance(subset_df_2, pd.DataFrame), True, "提取的子集数据（条件2）不是DataFrame类型")
        self.assertEqual(len(subset_df_2), 2, "提取的子集数据（条件2）数量不符合预期")

    # 测试 regression_analysis 函数是否能正常运行并输出回归分析相关指标（这里主要验证无报错情况以及返回结果格式正确）
    def test_regression_analysis(self):
        sample_data = pd.DataFrame({'X1': [1, 2, 3], 'G3': [4, 5, 6]})
        result = sda.regression_analysis(sample_data)
        self.assertEqual(isinstance(result, dict), True, "回归分析结果不是字典类型")
        self.assertEqual(set(result.keys()), {'mae', 'rmse', 'r2'}, "回归分析结果字典的键不符合预期")

    # 测试 classification_analysis 函数是否能正常运行，完成分类分析并展示相关图表（验证无报错情况以及返回结果格式正确）
    def test_classification_analysis(self):
        sample_data = pd.DataFrame({'X1': [1, 2, 3], 'G3': [4, 5, 6]})
        result = sda.classification_analysis(sample_data)
        self.assertEqual(isinstance(result, dict), True, "分类分析结果不是字典类型")
        self.assertEqual(set(result.keys()), {'Decision Tree', 'KNN', 'SVM'}, "分类分析结果字典的键不符合预期")
        for classifier_name in result.keys():
            expected_keys = {'accuracy', 'f1', 'confusion_matrix', 'classification_report'}
            if classifier_name == "SVM":
                expected_keys.add('roc_auc')
            self.assertEqual(set(result[classifier_name].keys()), expected_keys,
            f"{classifier_name}分类器结果字典的键不符合预期")

    # 测试 visualization 函数是否能正常展示各种可视化图表（验证无报错情况）
    def test_visualization(self):
        sample_data = pd.DataFrame({
            'age': [18, 19, 20],
            'G3': [80, 85, 90],
            'sex': ['0', '1', '0'],
            'traveltime': [10, 15, 20],
            'studytime': [2, 3, 4]
        })
        try:
            sda.visualization(sample_data)
            self.assertEqual(True, True)
        except Exception as e:
            print(f"测试visualization函数时出现异常: {e}")
            self.fail("可视化函数执行出现异常")

    # 测试 generate_report 函数是否能正确生成报告文件，并验证文件内容是否为字符串类型
    def test_generate_report(self):
        regression_results = {
            'mae': 1.0,
            'rmse': 1.0,
            'r2': 0.5
        }
        classification_results = {
            "Decision Tree": {'accuracy': 0.8, 'f1': 0.7, 'confusion_matrix': [[1, 0], [0, 1]]},
            "KNN": {'accuracy': 0.7, 'f1': 0.6, 'confusion_matrix': [[1, 1], [0, 1]]},
            "SVM": {'accuracy': 0.85, 'f1': 0.75, 'confusion_matrix': [[2, 0], [0, 1]]}
        }
        clustering_results = {
            'kmeans': {'silhouette_avg': 0.6},
            'hierarchical': {'silhouette_avg': 0.5}
        }
        visualization_results = "可视化示例描述"
        try:
            sda.generate_report(regression_results, classification_results, clustering_results, visualization_results)
            with open('system_analysis_report.txt', 'r', 'utf-8') as f:
                content = f.read()
            self.assertEqual(isinstance(content, str), True)
        except FileNotFoundError:
            self.fail("报告文件未生成")


# 功能测试 - 集成测试函数，模拟完整流程验证各函数协同工作是否正常
def integration_test():
    try:
        data_mat, data_por = sda.read_data()
        preprocessed_data_mat = sda.preprocess_data(data_mat)

        subset_condition_1 = preprocessed_data_mat['age'] >= 18
        subset_data_1 = sda.prepare_data_subset(preprocessed_data_mat, subset_condition_1)

        subset_condition_2 = preprocessed_data_mat['sex'] == 0
        subset_data_2 = sda.prepare_data_subset(preprocessed_data_mat, subset_condition_2)

        def score_above_average(df):
            average_score = df['G3'].mean()
            return df['G3'] > average_score

        subset_data_3 = sda.prepare_data_subset(preprocessed_data_mat, score_above_average)

        regression_results = sda.regression_analysis(preprocessed_data_mat)
        classification_results = sda.classification_analysis(preprocessed_data_mat)
        clustering_results = sda.clustering_analysis(preprocessed_data_mat)
        sda.visualization(preprocessed_data_mat)

        sda.generate_report(regression_results, classification_results, clustering_results, "可视化结果已展示")

        return True
    except Exception as e:
        print(f"集成测试出现异常: {e}")
        return False

# 性能测试函数，测试不同数据量下各分析模块的运行时间，以评估系统对大数据集的处理能力
def performance_test():
    row_numbers = [1000, 5000, 10000]  # 可根据需要调整测试的数据量大小
    for num_rows in row_numbers:
        print(f"正在测试数据量为 {num_rows} 行的情况：")
        # 生成模拟大数据集，这里完善添加了'address'列的生成逻辑，使其更贴近原数据结构
        large_df = pd.DataFrame({
            'age': np.random.randint(15, 25, size=num_rows),
            'sex': np.random.choice(['M', 'F'], size=num_rows),
            'school': np.random.choice(['GP', 'MS'], size=num_rows),
            'address': np.random.choice(['U', 'R'], size=num_rows),
            'famsize': np.random.choice(['GT3', 'LE3'], size=num_rows),
            'Pstatus': np.random.choice(['T', 'A'], size=num_rows),
            'Mjob': np.random.choice(['at_home', 'health','services', 'teacher', 'other'], size=num_rows),
            'Fjob': np.random.choice(['at_home', 'health','services', 'teacher', 'other'], size=num_rows),
            'reason': np.random.choice(['home', 'course','reputation', 'other'], size=num_rows),
            'guardian': np.random.choice(['mother', 'father', 'other'], size=num_rows),
            'schoolsup': np.random.choice(['no', 'yes'], size=num_rows),
            'famsup': np.random.choice(['no', 'yes'], size=num_rows),
            'paid': np.random.choice(['no', 'yes'], size=num_rows),
            'activities': np.random.choice(['no', 'yes'], size=num_rows),
            'nursery': np.random.choice(['no', 'yes'], size=num_rows),
            'higher': np.random.choice(['no', 'yes'], size=num_rows),
            'internet': np.random.choice(['no', 'yes'], size=num_rows),
            'romantic': np.random.choice(['no', 'yes'], size=num_rows),
            'G3': np.random.randint(0, 20, size=num_rows),
            'traveltime': np.random.randint(1, 5, size=num_rows),  # 添加'traveltime'列数据生成逻辑，这里简单生成1-4的随机整数，可按需调整
            'studytime': np.random.randint(1, 5, size=num_rows)  # 添加'studytime'列数据生成逻辑，这里简单生成1-4的随机整数，可按需调整
            # 其他列根据原数据特征添加相应的随机数据生成逻辑
        })


        # 预处理性能测试
        start_time = time.time()
        preprocessed_large_df = sda.preprocess_data(large_df)
        preprocess_time = time.time() - start_time
        print(f"预处理运行时间（{num_rows} 行数据）: {preprocess_time} 秒")

        # 回归分析性能测试
        start_time = time.time()
        regression_results = sda.regression_analysis(preprocessed_large_df)
        regression_time = time.time() - start_time
        print(f"回归分析运行时间（{num_rows} 行数据）: {regression_time} 秒")

        # 分类分析性能测试
        start_time = time.time()
        classification_results = sda.classification_analysis(preprocessed_large_df)
        classification_time = time.time() - start_time
        print(f"分类分析运行时间（{num_rows} 行数据）: {classification_time} 秒")

        # 聚类分析性能测试
        start_time = time.time()
        clustering_results = sda.clustering_analysis(preprocessed_large_df)
        clustering_time = time.time() - start_time
        print(f"聚类分析运行时间（{num_rows} 行数据）: {clustering_time} 秒")

if __name__ == '__main__':

    print("集成测试结果:", integration_test())
    performance_test()