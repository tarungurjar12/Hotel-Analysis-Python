import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_hotel_bookings(filepath):
    """
    Performs a comprehensive analysis of the hotel booking dataset.

    Args:
        filepath (str): The full path to the hotel_bookings_final.csv file.
    """
    # --- 1. Load and Prepare Data ---
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file was not found at {filepath}")
        return

    # Create output directory for plots
    if not os.path.exists('visualizations'):
        os.makedirs('visualizations')

    # --- Corrected Data Cleaning and Feature Engineering ---
    # Handle missing date values first
    df.dropna(subset=['check_in_date', 'check_out_date'], inplace=True)

    # Convert date columns to datetime objects
    df['booking_date'] = pd.to_datetime(df['booking_date'])
    df['check_in_date'] = pd.to_datetime(df['check_in_date'])
    df['check_out_date'] = pd.to_datetime(df['check_out_date'])

    # Standardize the 'booking_status' column to prevent errors
    # This removes leading/trailing spaces and makes it title case (e.g., "Cancelled")
    df['booking_status'] = df['booking_status'].str.strip().str.title()
    
    # Feature Engineering: Create new columns based on the correct date columns
    df['booking_month'] = df['booking_date'].dt.month_name()
    df['booking_year'] = df['booking_date'].dt.year
    df['total_stay_nights'] = (df['check_out_date'] - df['check_in_date']).dt.days
    df['lead_time'] = (df['check_in_date'] - df['booking_date']).dt.days

    # Filter out any illogical data, like negative stay nights or lead times
    df = df[(df['total_stay_nights'] >= 0) & (df['lead_time'] >= 0)]

    print("Data loaded and preprocessed successfully.")
    # For debugging: let's see the unique values in booking_status now
    print(f"Unique values in 'booking_status': {df['booking_status'].unique()}")
    print("\n" + "="*50 + "\n")


    # --- 2. Task 1: Identify Key Observations ---
    print("Task 1: Identifying Key Observations...")

    # 1.1: Meaningful Trend 1: Bookings Over Time
    plt.figure(figsize=(12, 6))
    all_months = pd.CategoricalDtype(['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'], ordered=True)
    df['booking_month'] = df['booking_month'].astype(all_months)
    # Added observed=False to silence the FutureWarning
    monthly_bookings = df.groupby(['booking_year', 'booking_month'], observed=False)['booking_status'].count()
    monthly_bookings.plot(kind='line', marker='o', linestyle='-')
    plt.title('Monthly Booking Volume', fontsize=16)
    plt.xlabel('Month-Year')
    plt.ylabel('Number of Bookings')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('visualizations/monthly_booking_volume.png')
    print("Saved plot: visualizations/monthly_booking_volume.png")
    plt.close()

    # 1.2: Booking patterns across channels, room types, and star ratings
    fig, axes = plt.subplots(3, 1, figsize=(12, 18))
    
    sns.countplot(ax=axes[0], data=df, x='booking_channel', order=df['booking_channel'].value_counts().index, hue='booking_channel', palette='viridis', legend=False)
    axes[0].set_title('Booking Distribution by Channel')
    axes[0].set_xlabel('Booking Channel')
    axes[0].set_ylabel('Number of Bookings')

    sns.countplot(ax=axes[1], data=df, x='room_type', order=df['room_type'].value_counts().index, hue='room_type', palette='plasma', legend=False)
    axes[1].set_title('Booking Distribution by Assigned Room Type')
    axes[1].set_xlabel('Room Type')
    axes[1].set_ylabel('Number of Bookings')

    sns.countplot(ax=axes[2], data=df, x='star_rating', order=df['star_rating'].value_counts().sort_index().index, hue='star_rating', palette='magma', legend=False)
    axes[2].set_title('Booking Distribution by Hotel Star Rating')
    axes[2].set_xlabel('Star Rating')
    axes[2].set_ylabel('Number of Bookings')

    plt.tight_layout()
    plt.savefig('visualizations/booking_distributions.png')
    print("Saved plot: visualizations/booking_distributions.png")
    plt.close()

    # 1.3: Cancellation behavior
    plt.figure(figsize=(8, 6))
    cancellation_counts = df['booking_status'].value_counts()
    plt.pie(cancellation_counts, labels=cancellation_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel', len(cancellation_counts)))
    plt.title('Overall Booking Status Distribution')
    plt.ylabel('')
    plt.savefig('visualizations/cancellation_rate_pie.png')
    print("Saved plot: visualizations/cancellation_rate_pie.png")
    plt.close()

    # Cancellation by channel
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='booking_channel', hue='booking_status', palette='Set2')
    plt.title('Booking Status by Booking Channel')
    plt.xlabel('Booking Channel')
    plt.ylabel('Number of Bookings')
    plt.legend(title='Booking Status')
    plt.tight_layout()
    plt.savefig('visualizations/cancellation_by_channel.png')
    print("Saved plot: visualizations/cancellation_by_channel.png")
    plt.close()
    print("\n" + "="*50 + "\n")


    # --- 3. Task 2: Root Cause Analysis ---
    print("Task 2: Performing Root Cause Analysis...")
    
    # 2.1: Cancellation patterns vs. lead time
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df, x='booking_status', y='lead_time', hue='booking_status', palette='Set2', legend=False)
    plt.title('Cancellation Behavior vs. Lead Time')
    plt.xlabel('Booking Status')
    plt.ylabel('Lead Time (Days)')
    plt.ylim(0, 400) # Capping lead time for better visualization
    plt.tight_layout()
    plt.savefig('visualizations/cancellation_vs_lead_time.png')
    print("Saved plot: visualizations/cancellation_vs_lead_time.png")
    plt.close()
    
    # 2.2: Why some channels perform better
    # The lambda function now correctly checks for "Cancelled"
    channel_performance = df.groupby('booking_channel').agg(
        total_bookings=('booking_status', 'count'),
        cancellations=('booking_status', lambda x: (x == 'Cancelled').sum()),
        avg_selling_price=('selling_price', 'mean')
    ).reset_index()
    channel_performance['cancellation_rate'] = (channel_performance['cancellations'] / channel_performance['total_bookings']) * 100
    print("\nChannel Performance Metrics:")
    print(channel_performance)

    # 2.3: Seasonal or temporal trends
    plt.figure(figsize=(14, 7))
    monthly_analysis = df.groupby('booking_month', observed=False).agg(
        avg_selling_price=('selling_price', 'mean'),
        avg_stay_length=('total_stay_nights', 'mean')
    )
    
    monthly_analysis['avg_selling_price'].plot(kind='bar', color='skyblue', position=0, width=0.4, label='Average Selling Price')
    plt.ylabel('Average Selling Price')
    plt.xlabel('Month')
    plt.title('Seasonal Trends: Selling Price and Stay Length')
    
    ax2 = plt.gca().twinx()
    monthly_analysis['avg_stay_length'].plot(kind='line', color='darkorange', marker='o', ax=ax2, label='Average Stay Length')
    ax2.set_ylabel('Average Stay Length (Nights)')
    
    lines, labels = plt.gca().get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')

    plt.tight_layout()
    plt.savefig('visualizations/seasonal_trends_price_stay.png')
    print("Saved plot: visualizations/seasonal_trends_price_stay.png")
    plt.close()
    
    print("\nAnalysis complete. Visualizations are saved in the 'visualizations' directory.")


if __name__ == '__main__':
    file_path = input("Enter the full path to 'Hotel_bookings_final.csv': ")
    analyze_hotel_bookings(file_path)
