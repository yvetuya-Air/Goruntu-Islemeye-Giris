
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <cmath>
#include <limits>
#include <iomanip>
#include <stdexcept>

// Distance euclidienne programmee manuellement
double euclideanDistance(const cv::Mat& a, const cv::Mat& b) {
    double sum = 0.0;

    for (int j = 0; j < a.cols; ++j) {
        double difference =
            static_cast<double>(a.at<float>(0, j))
            - static_cast<double>(b.at<float>(0, j));

        sum += difference * difference;
    }

    return std::sqrt(sum);
}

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
            || !cv::checkRange(Xtrain) || !cv::checkRange(Xtest))
            throw std::runtime_error("Matrices invalides.");

        cv::Mat confusion = cv::Mat::zeros(5, 5, CV_32S);
        int correct = 0;

        std::ofstream csv(folder + "predictions_1nn.csv");
        if (!csv)
            throw std::runtime_error("Impossible de sauvegarder le CSV.");

        csv << "test_index,true_label,predicted_label,nearest_train_index,distance\n";
        csv << std::setprecision(12);

        for (int i = 0; i < Xtest.rows; ++i) {
            double bestDistance = std::numeric_limits<double>::infinity();
            int nearestIndex = -1;

            // Comparaison uniquement avec les images d'entrainement
            for (int j = 0; j < Xtrain.rows; ++j) {
                double distance = euclideanDistance(
                    Xtest.row(i), Xtrain.row(j)
                );

                // En cas d'egalite, conserver le premier voisin.
                if (distance < bestDistance) {
                    bestDistance = distance;
                    nearestIndex = j;
                }
            }

            int prediction = ytrain.at<int>(nearestIndex, 0);
            int actual = ytest.at<int>(i, 0);

            if (actual < 0 || actual >= 5
                || prediction < 0 || prediction >= 5)
                throw std::runtime_error("Etiquette invalide.");

            if (prediction == actual)
                ++correct;

            confusion.at<int>(actual, prediction)++;

            csv << i << "," << actual << "," << prediction << ","
                << nearestIndex << "," << bestDistance << "\n";
        }

        std::cout << "Modele : notre propre 1-NN\n";
        std::cout << "Images d'entrainement : " << Xtrain.rows << "\n";
        std::cout << "Images de test : " << Xtest.rows << "\n";
        std::cout << "Predictions correctes : "
                  << correct << " / " << Xtest.rows << "\n";

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Exactitude : "
                  << 100.0 * correct / Xtest.rows << " %\n\n";

        std::cout << "Matrice de confusion :\n"
                  << "Lignes = classes reelles ; colonnes = predictions\n"
                  << "Ordre : airplanes, Motorbikes, watch, bonsai, butterfly\n"
                  << confusion << "\n\n";

        std::cout << "Fichier predictions_1nn.csv sauvegarde.\n";
        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
