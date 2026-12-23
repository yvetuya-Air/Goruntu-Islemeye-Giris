
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>

int main() {
    try {
        const std::string folder = "/content/nesne_project/";

        cv::FileStorage trainFile(
            folder + "training_features.yml.gz",
            cv::FileStorage::READ
        );
        cv::FileStorage testFile(
            folder + "test_features.yml.gz",
            cv::FileStorage::READ
        );

        if (!trainFile.isOpened() || !testFile.isOpened())
            throw std::runtime_error("Fichiers introuvables.");

        cv::Mat Xtrain, ytrain, Xtest, ytest;
        trainFile["X"] >> Xtrain;
        trainFile["y"] >> ytrain;
        testFile["X"] >> Xtest;
        testFile["y"] >> ytest;

        if (Xtrain.empty() || Xtest.empty()
            || Xtrain.type() != CV_32F || Xtest.type() != CV_32F
            || ytrain.type() != CV_32S || ytest.type() != CV_32S
            || Xtrain.cols != Xtest.cols
            || ytrain.rows != Xtrain.rows || ytrain.cols != 1
            || ytest.rows != Xtest.rows || ytest.cols != 1
            || Xtrain.rows < 5)
            throw std::runtime_error("Matrices invalides.");

        // Copie flottante des etiquettes pour KNearest.
        // Les etiquettes sauvegardees restent en CV_32S.
        cv::Mat responses;
        ytrain.convertTo(responses, CV_32F);

        auto model = cv::ml::KNearest::create();
        model->setIsClassifier(true);
        model->setAlgorithmType(cv::ml::KNearest::BRUTE_FORCE);

        // Seules les donnees d'entrainement sont utilisees ici.
        if (!model->train(Xtrain, cv::ml::ROW_SAMPLE, responses))
            throw std::runtime_error("Entrainement impossible.");

        std::cout << std::fixed << std::setprecision(2);

        for (int k : {1, 3, 5}) {
            cv::Mat predictions;
            model->findNearest(Xtest, k, predictions);

            cv::Mat confusion = cv::Mat::zeros(5, 5, CV_32S);
            int correct = 0;

            std::string filename =
                folder + "predictions_opencv_k" + std::to_string(k) + ".csv";

            std::ofstream output(filename);
            if (!output)
                throw std::runtime_error("Ecriture CSV impossible.");

            output << "test_index,true_label,predicted_label\n";

            for (int i = 0; i < Xtest.rows; ++i) {
                int actual = ytest.at<int>(i, 0);
                int predicted = cvRound(predictions.at<float>(i, 0));

                if (actual < 0 || actual >= 5
                    || predicted < 0 || predicted >= 5)
                    throw std::runtime_error("Etiquette invalide.");

                if (actual == predicted)
                    ++correct;

                confusion.at<int>(actual, predicted)++;

                output << i << "," << actual << ","
                       << predicted << "\n";
            }

            std::cout << "OpenCV KNearest : k = " << k << "\n";
            std::cout << "Predictions correctes : "
                      << correct << " / " << Xtest.rows << "\n";
            std::cout << "Exactitude : "
                      << 100.0 * correct / Xtest.rows << " %\n";
            std::cout << "Matrice de confusion :\n"
                      << confusion << "\n\n";
        }

        std::cout << "Les trois fichiers de predictions sont sauvegardes.\n";
        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
