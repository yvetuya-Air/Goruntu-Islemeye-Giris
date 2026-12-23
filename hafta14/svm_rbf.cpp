
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>

void checkData(const cv::Mat& X, const cv::Mat& y) {
    if (X.empty() || X.type() != CV_32F
        || y.type() != CV_32S || y.cols != 1
        || X.rows != y.rows || !cv::checkRange(X))
        throw std::runtime_error("Invalid matrices.");

    for (int i = 0; i < y.rows; ++i) {
        if (y.at<int>(i, 0) < 0 || y.at<int>(i, 0) >= 5)
            throw std::runtime_error("Invalid label.");
    }
}

int main() {
    try {
        cv::setRNGSeed(42);
        cv::setNumThreads(1);

        const std::string folder = "/content/nesne_project/";

        cv::FileStorage trainFile(
            folder + "training_features.yml.gz",
            cv::FileStorage::READ
        );

        if (!trainFile.isOpened())
            throw std::runtime_error("Training file not found.");

        cv::Mat Xtrain, ytrain;
        trainFile["X"] >> Xtrain;
        trainFile["y"] >> ytrain;
        trainFile.release();
        checkData(Xtrain, ytrain);

        auto svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(cv::ml::SVM::RBF);
        svm->setTermCriteria(cv::TermCriteria(
            cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS,
            10000, 1e-6
        ));

        auto trainingData = cv::ml::TrainData::create(
            Xtrain, cv::ml::ROW_SAMPLE, ytrain
        );

        cv::ml::ParamGrid cGrid(0.01, 100.0, 10.0);
        cv::ml::ParamGrid gammaGrid(0.001, 10.0, 10.0);

        std::cout << "Selecting C and gamma with trainAuto..." << std::endl;

        if (!svm->trainAuto(trainingData, 5, cGrid, gammaGrid))
            throw std::runtime_error("SVM training failed.");

        std::cout << "Selected C: " << svm->getC() << "\n";
        std::cout << "Selected gamma: " << svm->getGamma() << "\n";

        const std::string modelPath = folder + "svm_rbf.xml";
        svm->save(modelPath);
        svm.release();

        auto loaded = cv::ml::SVM::load(modelPath);

        if (loaded.empty() || !loaded->isTrained())
            throw std::runtime_error("Model loading failed.");

        std::cout << "Model saved and reloaded.\n";

        cv::FileStorage testFile(
            folder + "test_features.yml.gz",
            cv::FileStorage::READ
        );

        if (!testFile.isOpened())
            throw std::runtime_error("Test file not found.");

        cv::Mat Xtest, ytest;
        testFile["X"] >> Xtest;
        testFile["y"] >> ytest;
        testFile.release();
        checkData(Xtest, ytest);

        if (Xtest.cols != loaded->getVarCount())
            throw std::runtime_error("Incompatible dimensions.");

        cv::Mat predictions;
        loaded->predict(Xtest, predictions);

        cv::Mat confusion = cv::Mat::zeros(5, 5, CV_32S);
        int correct = 0;

        std::ofstream output(folder + "predictions_svm_rbf.csv");
        if (!output)
            throw std::runtime_error("Cannot write the CSV file.");

        output << "test_index,true_label,predicted_label\n";

        for (int i = 0; i < Xtest.rows; ++i) {
            int actual = ytest.at<int>(i, 0);
            int predicted = cvRound(predictions.at<float>(i, 0));

            if (predicted < 0 || predicted >= 5)
                throw std::runtime_error("Invalid prediction.");

            if (actual == predicted)
                ++correct;

            confusion.at<int>(actual, predicted)++;

            output << i << "," << actual << ","
                   << predicted << "\n";
        }

        std::cout << "\nModel: SVM RBF\n";
        std::cout << "Correct predictions: "
                  << correct << " / " << Xtest.rows << "\n";

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Accuracy: "
                  << 100.0 * correct / Xtest.rows << " %\n";

        std::cout << "Confusion matrix:\n"
                  << confusion << "\n";
        std::cout << "Class order: airplanes, Motorbikes, watch, bonsai, butterfly\n";
        std::cout << "Rows = actual classes; columns = predicted classes\n";
        std::cout << "\nSaved predictions_svm_rbf.csv.\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
