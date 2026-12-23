
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>

void loadData(const std::string& path, cv::Mat& X, cv::Mat& y) {
    cv::FileStorage file(path, cv::FileStorage::READ);

    if (!file.isOpened())
        throw std::runtime_error("Cannot open: " + path);

    file["X"] >> X;
    file["y"] >> y;

    if (X.empty() || X.type() != CV_32F
        || y.type() != CV_32S || y.cols != 1
        || X.rows != y.rows || !cv::checkRange(X))
        throw std::runtime_error("Invalid matrices.");

    for (int i = 0; i < y.rows; ++i) {
        if (y.at<int>(i, 0) < 0 || y.at<int>(i, 0) >= 5)
            throw std::runtime_error("Invalid class label.");
    }
}

int main() {
    try {
        cv::setRNGSeed(42);
        cv::setNumThreads(1);

        const std::string folder = "/content/nesne_project/";

        // Load training data only.
        cv::Mat Xtrain, ytrain;
        loadData(folder + "training_features.yml.gz", Xtrain, ytrain);

        // Mark features as numerical and the response as categorical.
        cv::Mat variableTypes(
            1, Xtrain.cols + 1, CV_8U,
            cv::Scalar(cv::ml::VAR_NUMERICAL)
        );
        variableTypes.at<unsigned char>(0, Xtrain.cols) =
            cv::ml::VAR_CATEGORICAL;

        auto trainingData = cv::ml::TrainData::create(
            Xtrain, cv::ml::ROW_SAMPLE, ytrain,
            cv::noArray(), cv::noArray(), cv::noArray(),
            variableTypes
        );

        // Fixed settings, chosen before evaluating the test set.
        auto forest = cv::ml::RTrees::create();
        forest->setMaxDepth(20);
        forest->setMinSampleCount(2);
        forest->setMaxCategories(5);
        forest->setCVFolds(0);
        forest->setUseSurrogates(false);
        forest->setCalculateVarImportance(false);

        // Zero selects OpenCV's automatic feature subset size.
        forest->setActiveVarCount(0);
        forest->setTermCriteria(
            cv::TermCriteria(cv::TermCriteria::MAX_ITER, 200, 0.0)
        );

        std::cout << "Training RTrees..." << std::endl;

        if (!forest->train(trainingData))
            throw std::runtime_error("RTrees training failed.");

        // Save and reload before testing.
        const std::string modelPath = folder + "rtrees.xml";
        forest->save(modelPath);
        forest.release();

        auto loaded = cv::ml::RTrees::load(modelPath);

        if (loaded.empty() || !loaded->isTrained()
            || !loaded->isClassifier())
            throw std::runtime_error("Failed to load a trained classifier.");

        std::cout << "Model saved and reloaded.\n";
        std::cout << "Number of trees: " << loaded->getRoots().size() << "\n";

        // Test data are loaded only after training.
        cv::Mat Xtest, ytest;
        loadData(folder + "test_features.yml.gz", Xtest, ytest);

        if (Xtest.cols != loaded->getVarCount())
            throw std::runtime_error("Incompatible feature dimensions.");

        cv::Mat predictions;
        loaded->predict(Xtest, predictions);

        cv::Mat confusion = cv::Mat::zeros(5, 5, CV_32S);
        int correct = 0;

        std::ofstream output(folder + "predictions_rtrees.csv");
        if (!output)
            throw std::runtime_error("Cannot write predictions CSV.");

        output << "test_index,true_label,predicted_label\n";

        for (int i = 0; i < Xtest.rows; ++i) {
            int actual = ytest.at<int>(i, 0);
            int predicted = cvRound(predictions.at<float>(i, 0));

            if (predicted < 0 || predicted >= 5)
                throw std::runtime_error("Invalid predicted label.");

            if (actual == predicted)
                ++correct;

            confusion.at<int>(actual, predicted)++;

            output << i << "," << actual << ","
                   << predicted << "\n";
        }

        std::cout << "\nModel: RTrees\n";
        std::cout << "Correct predictions: "
                  << correct << " / " << Xtest.rows << "\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Accuracy: "
                  << 100.0 * correct / Xtest.rows << " %\n";
        std::cout << "Confusion matrix:\n" << confusion << "\n";
        std::cout << "Class order: airplanes, Motorbikes, watch, bonsai, butterfly\n";
        std::cout << "Rows = actual classes; columns = predicted classes\n";
        std::cout << "\nSaved predictions_rtrees.csv.\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
