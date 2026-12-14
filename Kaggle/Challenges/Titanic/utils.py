import pandas as pd
import optuna

# Feature Engineering

def split_ticket(ticket: str) -> pd.Series:
    """ Split Ticket with Destination and Ticket number """
    result = ['U', ticket]
    if ' ' in ticket:
        # sometimes we have 2 spaces, we need split only by second space
        if ticket.count(' ') > 1:
            result = ticket.rsplit(' ', 1)
        else:
            result = ticket.split(' ')
    result[0] = result[0][0]  # get first letter of Destination

    return pd.Series(result)


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """ Perform feature engineering on the DataFrame """
    # Convert Cabin to boolean
    df['Cabin'] = df['Cabin'].notna()

    # Split Ticket with Destination and Ticket number
    df[['Destination', 'TicketNumber']] = df['Ticket'].apply(split_ticket)

    # Transform Cabin into Boolean
    df['Cabin'] = df['Cabin'].notna()

    # Cut Family Size into groups
    family_group = ['Alone', 'Small', 'Middle', 'Big']
    df['FamilySize'] = pd.cut(df['SibSp'] + df['Parch'] + 1,  # Calculate Family Size
                              [0, 1, 4, 7, 11],  # Define Family Size Groups
                              labels=family_group)  # Assign Family Size Groups

    df['Fare']= df['Fare'].fillna(df['Fare'].median())

    return df


class EarlyStoppingCallback:
    def __init__(
        self,
        patience=10,
        min_delta=0.0001,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = None
        self.no_improvement_count = 0

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return

        if self.best_value is None:
            self.best_value = trial.value
            return

        if trial.value > self.best_value + self.min_delta:
            self.best_value = trial.value
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1
            print(
                f"No improvement: "
                f"{self.no_improvement_count}/{self.patience}"
            )

        if self.no_improvement_count >= self.patience:
            print(
                f"Early stopping: no improvement in "
                f"{self.patience} trials."
            )
            study.stop()

early_stopping = EarlyStoppingCallback(
    patience=20,
    min_delta=0.0001,
)