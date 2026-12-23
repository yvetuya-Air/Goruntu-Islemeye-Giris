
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
        throw std::runtime_error("Matrices invalides.");

    for (int i = 0; i < y.rows; ++i) {
        if (y.at<int>(i, 0) < 0 || y.at<int>(i, 0) >= 5)
            throw std::runtime_error("Etiquette invalide.");
    }
}

int main() {
    try {
        cv::setRNGSeed(42);
        cv::setNumThreads(1);

        const std::string folder = "/content/nesne_project/";

        // 1. Charger uniquement les donnees d'entrainement
        cv::FileStorage trainFile(
            folder + "training_features.yml.gz",
            cv::FileStorage::READ
        );

        if (!trainFile.isOpened())
            throw std::runtime_error("Fichier training introuvable.");

        cv::Mat Xtrain, ytrain;
        trainFile["X"] >> Xtrain;
        trainFile["y"] >> ytrain;
        trainFile.release();
        checkData(Xtrain, ytrain);

        // 2. Configurer le SVM lineaire
        auto svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(cv::ml::SVM::LINEAR);
        svm->setTermCriteria(cv::TermCriteria(
            cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS,
            10000, 1e-6
        ));

        auto trainingData = cv::ml::TrainData::create(
            Xtrain, cv::ml::ROW_SAMPLE, ytrain
        );

        // Recherche de C sur une grille multiplicative.
        // Validation croisee a 5 plis, sans utiliser le test.
        cv::ml::ParamGrid cGrid(0.01, 100.0, 10.0);

        std::cout << "Selection de C avec trainAuto..." << std::endl;

        if (!svm->trainAuto(trainingData, 5, cGrid))
            throw std::runtime_error("Entrainement SVM echoue.");

        std::cout << "C choisi : " << svm->getC() << "\n";

        // 3. Sauvegarder, puis recharger le modele
        const std::string modelPath = folder + "svm_linear.xml";
        svm->save(modelPath);
        svm.release();

        auto loaded = cv::ml::SVM::load(modelPath);

        if (loaded.empty() || !loaded->isTrained())
            throw std::runtime_error("Rechargement du modele echoue.");

        std::cout << "Modele sauvegarde puis recharge.\n";

        // 4. Charger le test apres l'entrainement
        cv::FileStorage testFile(
            folder + "test_features.yml.gz",
            cv::FileStorage::READ
        );

        if (!testFile.isOpened())
            throw std::runtime_error("Fichier test introuvable.");

        cv::Mat Xtest, ytest;
        testFile["X"] >> Xtest;
        testFile["y"] >> ytest;
        testFile.release();
        checkData(Xtest, ytest);

        if (Xtest.cols != loaded->getVarCount())
            throw std::runtime_error("Dimensions incompatibles.");

        // 5. Predire avec le modele recharge
        cv::Mat predictions;
        loaded->predict(Xtest, predictions);

        cv::Mat confusion = cv::Mat::zeros(5, 5, CV_32S);
        int correct = 0;

        std::ofstream output(folder + "predictions_svm_linear.csv");
        if (!output)
            throw std::runtime_error("Ecriture CSV impossible.");

        output << "test_index,true_label,predicted_label\n";

        for (int i = 0; i < Xtest.rows; ++i) {
            int actual = ytest.at<int>(i, 0);
            int predicted = cvRound(predictions.at<float>(i, 0));

            if (predicted < 0 || predicted >= 5)
                throw std::runtime_error("Prediction invalide.");

            if (actual == predicted)
                ++correct;

            confusion.at<int>(actual, predicted)++;

            output << i << "," << actual << ","
                   << predicted << "\n";
        }

        std::cout << "\nModele : SVM LINEAR\n";
        std::cout << "Predictions correctes : "
                  << correct << " / " << Xtest.rows << "\n";

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Exactitude : "
                  << 100.0 * correct / Xtest.rows << " %\n";

        std::cout << "Matrice de confusion :\n"
                  << confusion << "\n";
        std::cout << "Ordre : airplanes, Motorbikes, watch, bonsai, butterfly\n";
        std::cout << "Lignes = classes reelles ; colonnes = predictions\n";
        std::cout << "\nFichier predictions_svm_linear.csv sauvegarde.\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
