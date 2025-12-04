# extract_features.py
from cnn_features import CNNFeatureExtractor

extractor = CNNFeatureExtractor(data_dir='data', output_dir='features')
extractor.process()
