
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <stdexcept>

struct FeatureSet {
    std::string name;
    int start;
    int end;
};

void loadData(const std::string& path, cv::Mat& X, cv::Mat& y) {
    cv::FileStorage file(path, cv::FileStorage::READ);
    if (!file.isOpened())
        throw std::runtime_error("Cannot open: " + path);

    file["X"] >> X;
    file["y"] >> y;

    if (X.empty() || X.type() != CV_32F || X.cols != 8404
        || y.type() != CV_32S || y.cols != 1
        || y.rows != X.rows || !cv::checkRange(X))
        throw std::runtime_error("Invalid feature matrices.");

    for (int i = 0; i < y.rows; ++i)
        if (y.at<int>(i, 0) < 0 || y.at<int>(i, 0) >= 5)
            throw std::runtime_error("Invalid class label.");
}

int main() {
    try {
        cv::setNumThreads(1);
        const std::string folder = "/content/nesne_project/";

        cv::Mat Xtrain, ytrain;
        loadData(folder + "training_features.yml.gz", Xtrain, ytrain);

        std::vector<FeatureSet> sets = {
            {"Color", 0, 48},
            {"LBP", 48, 304},
            {"HOG", 304, 8404},
            {"All", 0, 8404}
        };

        // Train and save all four models before loading test data.
        for (const auto& feature : sets) {
            cv::setRNGSeed(42);

            cv::Mat train = Xtrain.colRange(
                feature.start, feature.end
            ).clone();

            auto data = cv::ml::TrainData::create(
                train, cv::ml::ROW_SAMPLE, ytrain
            );

            auto svm = cv::ml::SVM::create();
            svm->setType(cv::ml::SVM::C_SVC);
            svm->setKernel(cv::ml::SVM::RBF);
            svm->setTermCriteria(cv::TermCriteria(
                cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS,
                10000, 1e-6
            ));

            std::cout << "Training: " << feature.name << std::endl;

            if (!svm->trainAuto(
                data, 5,
                cv::ml::ParamGrid(0.01, 100.0, 10.0),
                cv::ml::ParamGrid(0.001, 10.0, 10.0)
            ))
                throw std::runtime_error("Training failed.");

            svm->save(
                folder + "svm_rbf_features_" + feature.name + ".xml"
            );
        }

        // Evaluate only after all training is complete.
        cv::Mat Xtest, ytest;
        loadData(folder + "test_features.yml.gz", Xtest, ytest);

        std::ofstream summary(folder + "feature_comparison.csv");
        if (!summary)
            throw std::runtime_error("Cannot write comparison CSV.");

        summary << "features,dimensions,C,gamma,correct,total,accuracy_percent\n";
        summary << std::setprecision(12);

        for (const auto& feature : sets) {
            auto model = cv::ml::SVM::load(
                folder + "svm_rbf_features_" + feature.name + ".xml"
            );

            if (model.empty() || !model->isTrained())
                throw std::runtime_error("Model loading failed.");

            cv::Mat test = Xtest.colRange(
                feature.start, feature.end
            ).clone();

            if (test.cols != model->getVarCount())
                throw std::runtime_error("Feature dimension mismatch.");

            cv::Mat predictions;
            model->predict(test, predictions);

            std::ofstream output(
                folder + "predictions_features_" + feature.name + ".csv"
            );
            if (!output)
                throw std::runtime_error("Cannot write predictions CSV.");

            output << "test_index,true_label,predicted_label\n";
            int correct = 0;

            for (int i = 0; i < test.rows; ++i) {
                int actual = ytest.at<int>(i, 0);
                int predicted = cvRound(predictions.at<float>(i, 0));

                if (actual == predicted)
                    ++correct;

                output << i << "," << actual << "," << predicted << "\n";
            }

            double accuracy = 100.0 * correct / test.rows;

            summary << feature.name << "," << test.cols << ","
                    << model->getC() << "," << model->getGamma() << ","
                    << correct << "," << test.rows << "," << accuracy << "\n";

            std::cout << feature.name
                      << ": " << correct << "/" << test.rows
                      << " | Accuracy: " << std::fixed
                      << std::setprecision(2) << accuracy << "%\n";
        }

        std::cout << "Saved feature_comparison.csv and four models.\n";
        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
