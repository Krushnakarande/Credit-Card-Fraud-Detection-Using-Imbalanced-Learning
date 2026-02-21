

from src.preprocessing import load_data, split_data, apply_smote
from src.model import train_logistic_regression, train_random_forest
from src.evaluation import evaluate_model


def main():

    
    df = load_data("data/creditcard.csv")

    
    X_train, X_test, y_train, y_test = split_data(df)

    
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    print("Training Logistic Regression...")
    lr_model = train_logistic_regression(X_train_res, y_train_res)
    evaluate_model(lr_model, X_test, y_test)

    print("\nTraining Random Forest...")
    rf_model = train_random_forest(X_train_res, y_train_res)
    evaluate_model(rf_model, X_test, y_test)


if __name__ == "__main__":
    main()